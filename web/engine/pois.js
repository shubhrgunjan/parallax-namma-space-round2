// pois.js — Points of Interest: storage, 3-D markers/labels, zone picking and search.

import * as THREE from "three";
import { CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { pointInPolygon } from "./navgrid.js";

export const CATEGORY_COLORS = {
  room: "#7c4dff",
  item: "#e8710a",
  facility: "#1a73e8",
  desk: "#d01884",
};
export const CATEGORY_LABELS = { room: "Rooms", item: "Items", facility: "Facilities", desk: "Desks" };
export const CATEGORY_GLYPH = { room: "▢", item: "●", facility: "i", desk: "▬" };
const colorOf = (poi) => CATEGORY_COLORS[poi.category] ?? "#e2e8f0";

// ── persistence ───────────────────────────────────────────────────────────────
// Published POIs come with the scene (pois.json). Local edits live in localStorage
// until exported, so annotators can work on the live site without a backend.
export class PoiStore {
  // local=true keeps edits in this browser (static sites, samples); otherwise the
  // viewer saves them to the backend and the published list is the source of truth.
  constructor(sceneId, published, { local = true } = {}) {
    this.key = `namma-space:pois:${sceneId}`;
    this.local = local;
    this.published = published;
    this.items = published;
    this.edited = false;
    if (!local) return;
    try {
      const saved = JSON.parse(localStorage.getItem(this.key) || "null");
      if (Array.isArray(saved)) { this.items = saved; this.edited = true; }
    } catch { /* storage unavailable: work in memory */ }
  }
  #save() {
    this.edited = true;
    if (!this.local) return;
    try { localStorage.setItem(this.key, JSON.stringify(this.items)); } catch { /* ignore */ }
  }
  get(id) { return this.items.find((p) => p.id === id); }
  upsert(poi) {
    const i = this.items.findIndex((p) => p.id === poi.id);
    this.items = i >= 0 ? this.items.map((p, k) => (k === i ? poi : p)) : [...this.items, poi];
    this.#save();
  }
  remove(id) { this.items = this.items.filter((p) => p.id !== id); this.#save(); }
  replaceAll(list) { this.items = list; this.#save(); }
  revert() {
    this.items = this.published;
    this.edited = false;
    try { localStorage.removeItem(this.key); } catch { /* ignore */ }
  }
  newId(name) {
    const base = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "poi";
    let id = base, n = 2;
    while (this.get(id)) id = `${base}-${n++}`;
    return id;
  }
}

// ── search ────────────────────────────────────────────────────────────────────
const norm = (s) => s.toLowerCase().normalize("NFKD").replace(/[^a-z0-9 ]+/g, " ").trim();
const stem = (w) => (w.length > 3 && w.endsWith("s") ? w.slice(0, -1) : w);
const tokens = (s) => norm(s).split(/\s+/).filter(Boolean).map(stem);

function editDistanceAtMost1(a, b) {
  if (Math.abs(a.length - b.length) > 1) return false;
  let i = 0, j = 0, edits = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) { i++; j++; continue; }
    if (++edits > 1) return false;
    if (a.length > b.length) i++;
    else if (a.length < b.length) j++;
    else { i++; j++; }
  }
  return edits + (a.length - i) + (b.length - j) <= 1;
}

// Ranks POIs for a free-text query; tolerant to plurals, word order and one typo per word.
export function searchPois(pois, query) {
  const q = tokens(query);
  if (!q.length) return [];
  const results = [];
  for (const poi of pois) {
    const nameT = tokens(poi.name);
    const otherT = tokens([poi.category, ...(poi.tags || []), poi.description || ""].join(" "));
    let score = 0, matched = 0;
    for (const t of q) {
      let best = 0;
      for (const w of nameT) {
        if (w === t) best = Math.max(best, 4);
        else if (w.startsWith(t)) best = Math.max(best, 3);
        else if (t.length >= 4 && editDistanceAtMost1(w, t)) best = Math.max(best, 2);
        else if (t.length >= 3 && w.includes(t)) best = Math.max(best, 1.5);
      }
      for (const w of otherT) {
        if (w === t || w.startsWith(t)) best = Math.max(best, 2);
        else if (t.length >= 4 && editDistanceAtMost1(w, t)) best = Math.max(best, 1);
      }
      if (best > 0) matched++;
      score += best;
    }
    if (matched === 0) continue;
    // Every query word should match something; partial matches rank far lower.
    score *= matched / q.length;
    if (norm(poi.name) === norm(query)) score += 5;
    results.push({ poi, score });
  }
  return results.sort((a, b) => b.score - a.score).map((r) => r.poi);
}

// ── 3-D layer ─────────────────────────────────────────────────────────────────
export class PoiLayer {
  constructor(scene, grid, { onSelect = () => {} } = {}) {
    this.scene = scene;
    this.grid = grid;
    this.onSelect = onSelect;
    this.root = new THREE.Group();
    this.root.name = "pois";
    scene.add(this.root);
    this.entries = new Map();
    this.selected = null;
    this.zoneMesh = null;
    this.draft = null;
  }

  setPois(pois) {
    for (const e of this.entries.values()) { this.root.remove(e.group); e.label.element.remove(); }
    this.entries.clear();
    for (const poi of pois) this.#add(poi);
    if (this.selected && !this.entries.has(this.selected.id)) this.select(null);
  }

  labelHeight(poi) {
    if (poi.photo) return Math.max(0.3, poi.position[1] + 0.18);
    return poi.category === "room" ? 2.15 : Math.max(1.2, (poi.position[1] || 0) + 0.6);
  }

  #add(poi) {
    const color = colorOf(poi);
    const group = new THREE.Group();
    const [x, , z] = poi.position;
    const top = this.labelHeight(poi);
    group.position.set(x, 0, z);

    if (poi.category !== "room" && !poi.photo) {
      const stem = new THREE.Mesh(
        new THREE.CylinderGeometry(0.008, 0.008, top - 0.1, 6),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.6, depthTest: false }),
      );
      stem.position.y = (top - 0.1) / 2;
      group.add(stem);
    }
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(poi.category === "room" ? 0.0001 : 0.05, 12, 8),
      new THREE.MeshBasicMaterial({ color, depthTest: false }),
    );
    dot.position.y = top - 0.1;
    group.add(dot);

    const el = document.createElement("button");
    el.type = "button";
    el.className = `poi-label ${poi.category}${poi.photo ? " identified" : ""}`;
    el.setAttribute("aria-label", poi.name);
    el.style.setProperty("--c", color);
    const glyph = document.createElement("i");
    glyph.textContent = CATEGORY_GLYPH[poi.category] ?? "●";
    const name = document.createElement("span");
    name.textContent = poi.name;
    el.append(glyph, name);
    el.addEventListener("pointerdown", (e) => e.stopPropagation());
    el.addEventListener("click", (e) => { e.stopPropagation(); this.onSelect(poi); });
    const label = new CSS2DObject(el);
    label.position.set(0, top, 0);
    group.add(label);

    this.root.add(group);
    this.entries.set(poi.id, { poi, group, label });
  }

  select(poi) {
    for (const e of this.entries.values()) e.label.element.classList.toggle("selected", e.poi === poi);
    this.selected = poi;
    this.showZone(poi);
  }

  // Floor highlight of a POI's zone (circle or room outline).
  showZone(poi, color) {
    if (this.zoneMesh) { this.scene.remove(this.zoneMesh); this.zoneMesh.traverse((o) => o.geometry?.dispose()); this.zoneMesh = null; }
    if (!poi) return;
    const c = new THREE.Color(color || colorOf(poi));
    let shape;
    if (poi.zone?.type === "polygon" && poi.zone.points.length >= 3) {
      shape = new THREE.Shape(poi.zone.points.map(([x, z]) => new THREE.Vector2(x, -z)));
    } else {
      shape = new THREE.Shape();
      shape.absarc(poi.position[0], -poi.position[2], poi.zone?.radius ?? 0.8, 0, Math.PI * 2, false);
    }
    const g = new THREE.Group();
    const fill = new THREE.Mesh(new THREE.ShapeGeometry(shape, 32),
      new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0.16, depthWrite: false, side: THREE.DoubleSide }));
    const pts = shape.getPoints(64);
    const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts.map((p) => new THREE.Vector3(p.x, p.y, 0))),
      new THREE.LineBasicMaterial({ color: c, transparent: true, opacity: 0.9 }));
    g.add(fill, line);
    g.rotation.x = -Math.PI / 2;
    g.position.y = 0.02;
    g.renderOrder = 2;
    this.zoneMesh = g;
    this.scene.add(g);
  }

  /**
   * Find what the user clicked: cast the view ray through the occupancy grid
   * (first obstacle column or the floor), then look up the POI zone at that spot.
   * Items (small zones) win over the rooms that contain them.
   */
  pick(raycaster) {
    const hit = this.rayHit(raycaster.ray);
    // labels/dots near the ray take priority (they are drawn on top of everything)
    let best = null, bestD = 0.35;
    for (const { poi } of this.entries.values()) {
      const p = new THREE.Vector3(poi.position[0], poi.photo ? poi.position[1] : this.labelHeight(poi) - 0.1, poi.position[2]);
      const along = p.clone().sub(raycaster.ray.origin).dot(raycaster.ray.direction);
      const d = raycaster.ray.distanceToPoint(p) / Math.max(1, along / 6);
      if (along > 0 && d < bestD) { best = poi; bestD = d; }
    }
    if (best) return { poi: best, point: hit };
    if (!hit) return { poi: null, point: null };
    return { poi: this.poiAt(hit.x, hit.z), point: hit };
  }

  poiAt(x, z) {
    let room = null, item = null, itemD = Infinity;
    for (const { poi } of this.entries.values()) {
      const zone = poi.zone || { type: "circle", radius: 0.8 };
      if (zone.type === "polygon") {
        if (pointInPolygon(x, z, zone.points)) room = poi;
      } else {
        const d = Math.hypot(x - poi.position[0], z - poi.position[2]);
        if (d <= zone.radius && d < itemD) { item = poi; itemD = d; }
      }
    }
    return item || room;
  }

  // March the ray through the grid: stop at the floor or at a blocked column below 2 m.
  rayHit(ray) {
    const o = ray.origin, d = ray.direction;
    const step = this.grid.cell * 0.5;
    for (let t = 0.2; t < 60; t += step) {
      const x = o.x + d.x * t, y = o.y + d.y * t, z = o.z + d.z * t;
      const [cx, cz] = this.grid.toCell(x, z);
      if (!this.grid.inBounds(cx, cz)) { if (y < 0) return null; continue; }
      if (y <= 0) {
        const tf = -o.y / d.y;
        return new THREE.Vector3(o.x + d.x * tf, 0, o.z + d.z * tf);
      }
      if (y < 2.0 && !this.grid.isFree(x, z)) return new THREE.Vector3(x, y, z);
    }
    return null;
  }

  // Hide labels that are far away or behind walls (2-D visibility on the grid).
  updateVisibility(camera) {
    const cx = camera.position.x, cz = camera.position.z;
    for (const { poi, label } of this.entries.values()) {
      const [px, , pz] = poi.position;
      const dist = Math.hypot(px - cx, pz - cz);
      let visible = dist < 30;
      if (visible && poi !== this.selected && dist > 1) {
        visible = this.#seen(cx, cz, px, pz, poi.category === "room" ? 0 : 0.9);
        if (!visible && poi.zone?.type === "polygon") visible = pointInPolygon(cx, cz, poi.zone.points);
      }
      label.element.classList.toggle("faded", !visible);
      label.element.tabIndex = visible ? 0 : -1;
    }
  }

  #seen(ax, az, bx, bz, stopShort) {
    const dx = bx - ax, dz = bz - az;
    const len = Math.hypot(dx, dz);
    const end = Math.max(0, len - stopShort);
    const step = this.grid.cell;
    let blockedRun = 0;
    for (let t = 0.3; t < end; t += step) {
      if (!this.grid.isFree(ax + (dx / len) * t, az + (dz / len) * t)) { if (++blockedRun >= 2) return false; }
      else blockedRun = 0;
    }
    return true;
  }

  // ── editor helpers ──────────────────────────────────────────────────────────
  drawDraft(points) {
    if (this.draft) { this.scene.remove(this.draft); this.draft.geometry.dispose(); this.draft = null; }
    if (!points?.length) return;
    const g = new THREE.BufferGeometry().setFromPoints(points.map(([x, z]) => new THREE.Vector3(x, 0.03, z)));
    this.draft = points.length > 2
      ? new THREE.LineLoop(g, new THREE.LineBasicMaterial({ color: "#34d399" }))
      : new THREE.Line(g, new THREE.LineBasicMaterial({ color: "#34d399" }));
    this.scene.add(this.draft);
  }
}
