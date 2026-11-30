// layout-editor.js — review and edit a space's layout plan (scene_graph.json v2) before it is built in 3D.
//
// World coordinates are metres on the floor plane: x right, z down on screen (y is height). The plan is drawn into one
// SVG in screen space every animation frame the view or the plan changed; hit-testing is done in plan coordinates.

import { api, sceneIdFromUrl, backend } from "./api.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const sceneId = sceneIdFromUrl();
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const snapCm = (v) => Math.round(v * 100) / 100;
const DEG = 180 / Math.PI;

// ── categories ──────────────────────────────────────────────────────────────
const DEFAULT_SIZE = {
  chair: [0.55, 0.85, 0.55], "office chair": [0.6, 1.1, 0.6], armchair: [0.8, 0.85, 0.8], sofa: [2.0, 0.85, 0.9],
  table: [1.4, 0.75, 0.7], desk: [1.4, 0.75, 0.7], "coffee table": [1.0, 0.45, 0.6], monitor: [0.55, 0.45, 0.2],
  television: [1.45, 0.85, 0.1], keyboard: [0.45, 0.03, 0.15], "computer mouse": [0.07, 0.04, 0.11], laptop: [0.32, 0.02, 0.22],
  "bean bag": [0.75, 0.7, 0.75], cabinet: [0.9, 1.8, 0.45], wardrobe: [1.0, 2.0, 0.6], shelf: [0.8, 1.6, 0.35],
  printer: [0.45, 0.2, 0.35], bottle: [0.08, 0.25, 0.08], cup: [0.09, 0.1, 0.09], backpack: [0.32, 0.45, 0.2], bag: [0.4, 0.35, 0.2],
  plant: [0.4, 0.9, 0.4], lamp: [0.35, 1.5, 0.35], rug: [2.0, 0.01, 1.4], whiteboard: [1.5, 1.8, 0.5], box: [0.4, 0.3, 0.3],
  tripod: [0.6, 1.5, 0.6], robot: [0.35, 0.2, 0.3], "trash can": [0.3, 0.45, 0.3], bed: [2.0, 0.6, 1.6],
};
const FLOOR_STANDING = new Set(["chair", "office chair", "armchair", "table", "desk", "coffee table", "sofa", "bean bag", "cabinet",
  "wardrobe", "shelf", "bookshelf", "bed", "bench", "stool", "refrigerator", "tripod", "trash can", "plant", "whiteboard"]);
const GROUPS = [
  [["chair", "office chair", "armchair", "sofa", "bean bag", "stool", "bench", "bed"], "#a78bfa"],
  [["table", "desk", "coffee table", "counter"], "#f59e0b"],
  [["cabinet", "wardrobe", "shelf", "bookshelf", "drawer unit", "refrigerator"], "#34c77b"],
  [["monitor", "television", "laptop", "keyboard", "computer mouse", "printer", "speaker", "phone", "router", "projector"], "#5aa9ff"],
  [["rug", "curtain"], "#94a3b8"],
  [["backpack", "bag", "suitcase", "box", "basket", "trash can"], "#fb923c"],
  [["bottle", "cup", "book", "plant", "vase", "lamp", "clock", "picture frame"], "#f472b6"],
];
function colourOf(label) {
  for (const [labels, c] of GROUPS) if (labels.includes(label)) return c;
  let h = 0;
  for (const ch of String(label)) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return `hsl(${h % 360} 65% 62%)`;
}

// ── state ───────────────────────────────────────────────────────────────────
let graph = null, bg = null, cameras = [], jobState = null, viewsBase = "", editable = true;
let undoStack = [], redoStack = [], dirty = false, saving = false;
let sel = new Set();            // object ids
let selWall = -1, selVert = -1; // wall index / floor vertex index
let hidden = new Set();
let tool = "select";
let view = { s: 60, tx: 0, ty: 0 };   // screen = world * s + t
let drag = null;                       // active pointer gesture
let wallStart = null;                  // first point of a wall being drawn
let hover = null;                      // world point under the cursor
let spaceDown = false;
let needsDraw = true;
const svg = $("canvas");

const objects = () => graph?.objects || [];
const byId = (id) => objects().find((o) => o.id === id);
const visibleObjects = () => objects().filter((o) => !hidden.has(o.id));

// ── geometry ────────────────────────────────────────────────────────────────
function axes(o) {
  const c = Math.cos(o.yaw || 0), s = Math.sin(o.yaw || 0);
  return { ux: [c, s], uz: [-s, c] };
}
function corners(o) {
  const { ux, uz } = axes(o);
  const [w, , d] = o.size;
  const cx = o.center[0], cz = o.center[2];
  return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => [cx + ux[0] * a * w / 2 + uz[0] * b * d / 2, cz + ux[1] * a * w / 2 + uz[1] * b * d / 2]);
}
function toLocal(o, p) {
  const { ux, uz } = axes(o);
  const dx = p[0] - o.center[0], dz = p[1] - o.center[2];
  return [dx * ux[0] + dz * ux[1], dx * uz[0] + dz * uz[1]];
}
function inside(o, p, pad = 0) {
  const [lx, lz] = toLocal(o, p);
  return Math.abs(lx) <= o.size[0] / 2 + pad && Math.abs(lz) <= o.size[2] / 2 + pad;
}
const bottom = (o) => o.center[1] - o.size[1] / 2;
const top = (o) => o.center[1] + o.size[1] / 2;
function setBottom(o, b) { o.center[1] = b + o.size[1] / 2; }
function polyArea(P) {
  let a = 0;
  for (let i = 0; i < P.length; i++) { const p = P[i], q = P[(i + 1) % P.length]; a += p[0] * q[1] - q[0] * p[1]; }
  return a / 2;
}
function clipPoly(subject, clip) {   // Sutherland–Hodgman, both convex
  let out = subject;
  const ccw = polyArea(clip) > 0 ? 1 : -1;
  for (let i = 0; i < clip.length && out.length; i++) {
    const a = clip[i], b = clip[(i + 1) % clip.length];
    const side = (p) => ccw * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]));
    const input = out;
    out = [];
    for (let j = 0; j < input.length; j++) {
      const p = input[j], q = input[(j + 1) % input.length];
      const sp = side(p), sq = side(q);
      if (sp >= 0) out.push(p);
      if ((sp >= 0) !== (sq >= 0)) { const t = sp / (sp - sq); out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]); }
    }
  }
  return out;
}
function overlapFrac(a, b) {
  const A = corners(a), B = corners(b);
  const inter = Math.abs(polyArea(clipPoly(A, B)));
  return inter / Math.max(1e-6, Math.min(Math.abs(polyArea(A)), Math.abs(polyArea(B))));
}
function pointInPoly(p, P) {
  let ins = false;
  for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
    const a = P[i], b = P[j];
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1] + 1e-12) + a[0]) ins = !ins;
  }
  return ins;
}
function segIntersect(p1, p2, p3, p4) {
  const d = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  const d1 = d(p3, p4, p1), d2 = d(p3, p4, p2), d3 = d(p1, p2, p3), d4 = d(p1, p2, p4);
  return ((d1 > 0) !== (d2 > 0)) && ((d3 > 0) !== (d4 > 0));
}
function segDist(p, a, b) {
  const vx = b[0] - a[0], vz = b[1] - a[1];
  const t = clamp(((p[0] - a[0]) * vx + (p[1] - a[1]) * vz) / (vx * vx + vz * vz || 1), 0, 1);
  return Math.hypot(p[0] - a[0] - t * vx, p[1] - a[1] - t * vz);
}
function wallHitsObject(w, o) {
  const shrunk = { ...o, size: [Math.max(0, o.size[0] - 0.04), o.size[1], Math.max(0, o.size[2] - 0.04)] };
  if (inside(shrunk, w.a) || inside(shrunk, w.b)) return true;
  const C = corners(shrunk);
  for (let i = 0; i < 4; i++) if (segIntersect(w.a, w.b, C[i], C[(i + 1) % 4])) return true;
  return false;
}
function updateFootprint(o) { o.footprint = corners(o).map((p) => [+p[0].toFixed(4), +p[1].toFixed(4)]); }

// ── view transform ──────────────────────────────────────────────────────────
const sx = (x) => x * view.s + view.tx;
const sy = (z) => z * view.s + view.ty;
function toWorld(ev) {
  const r = svg.getBoundingClientRect();
  return [(ev.clientX - r.left - view.tx) / view.s, (ev.clientY - r.top - view.ty) / view.s];
}
function planBounds() {
  const pts = [];
  (graph?.room?.floor_polygon || []).forEach((p) => pts.push(p));
  (graph?.room?.walls || []).forEach((w) => { pts.push(w.a, w.b); });
  objects().forEach((o) => corners(o).forEach((p) => pts.push(p)));
  if (!pts.length && bg) return [bg.bounds[0], bg.bounds[1], bg.bounds[2], bg.bounds[3]];
  if (!pts.length) return [-3, -3, 3, 3];
  const xs = pts.map((p) => p[0]), zs = pts.map((p) => p[1]);
  return [Math.min(...xs), Math.min(...zs), Math.max(...xs), Math.max(...zs)];
}
function fit(bounds = planBounds(), pad = 40) {
  const r = svg.getBoundingClientRect();
  const [x0, z0, x1, z1] = bounds;
  const s = Math.min((r.width - 2 * pad) / Math.max(0.5, x1 - x0), (r.height - 2 * pad) / Math.max(0.5, z1 - z0));
  view.s = clamp(s, 8, 2000);
  view.tx = r.width / 2 - ((x0 + x1) / 2) * view.s;
  view.ty = r.height / 2 - ((z0 + z1) / 2) * view.s;
  redraw();
}
function focusOn(ids) {
  const os = ids.map(byId).filter(Boolean);
  if (!os.length) return;
  const pts = os.flatMap(corners);
  const xs = pts.map((p) => p[0]), zs = pts.map((p) => p[1]);
  const b = [Math.min(...xs), Math.min(...zs), Math.max(...xs), Math.max(...zs)];
  const r = svg.getBoundingClientRect();
  const span = Math.max(b[2] - b[0], b[3] - b[1], 1.2);
  const s = clamp(Math.min(r.width, r.height) * 0.45 / span, 20, 600);
  view.s = Math.max(view.s, Math.min(s, view.s * 2.5));
  view.tx = r.width / 2 - ((b[0] + b[2]) / 2) * view.s;
  view.ty = r.height / 2 - ((b[1] + b[3]) / 2) * view.s;
  redraw();
}

// ── undo / dirty ────────────────────────────────────────────────────────────
const snapshot = () => JSON.stringify({ objects: graph.objects, room: graph.room, architecture: graph.architecture });
function restore(snap) {
  const s = JSON.parse(snap);
  graph.objects = s.objects; graph.room = s.room; graph.architecture = s.architecture;
  sel = new Set([...sel].filter((id) => byId(id)));
  selWall = -1; selVert = -1;
}
function begin() {           // call before a mutation
  undoStack.push(snapshot());
  if (undoStack.length > 120) undoStack.shift();
  redoStack = [];
}
function changed() { dirty = true; renderChrome(); renderPanels(); redraw(); scheduleCheckImage(); }
function undo() { if (!undoStack.length) return; redoStack.push(snapshot()); restore(undoStack.pop()); changed(); }
function redo() { if (!redoStack.length) return; undoStack.push(snapshot()); restore(redoStack.pop()); changed(); }
function markEdited(o) { o.edited = true; o.locked = true; updateFootprint(o); }

// ── rendering ───────────────────────────────────────────────────────────────
function redraw() { if (!needsDraw) { needsDraw = true; requestAnimationFrame(draw); } }
needsDraw = false;
function niceStep(px) {      // metres giving roughly px screen pixels
  const m = px / view.s;
  const p = Math.pow(10, Math.floor(Math.log10(m)));
  for (const k of [1, 2, 5, 10]) if (k * p >= m) return k * p;
  return 10 * p;
}
function draw() {
  needsDraw = false;
  if (!graph) { svg.innerHTML = ""; return; }
  const r = svg.getBoundingClientRect();
  const W = r.width, H = r.height;
  const wx0 = -view.tx / view.s, wz0 = -view.ty / view.s, wx1 = (W - view.tx) / view.s, wz1 = (H - view.ty) / view.s;
  const out = [];
  // background scan photo
  if (bg && $("v-bg").checked) {
    const [x0, z0, x1, z1] = bg.bounds;
    out.push(`<image href="${esc(bg.url)}" x="${sx(x0)}" y="${sy(z0)}" width="${(x1 - x0) * view.s}" height="${(z1 - z0) * view.s}" preserveAspectRatio="none" opacity="${$("v-bg-op").value}"/>`);
  }
  // grid
  const g = [];
  if (view.s > 120) {
    for (let x = Math.ceil(wx0 * 10) / 10; x <= wx1; x += 0.1) if (Math.abs(x - Math.round(x)) > 1e-3) g.push(`M${sx(x).toFixed(1)} 0V${H}`);
    for (let z = Math.ceil(wz0 * 10) / 10; z <= wz1; z += 0.1) if (Math.abs(z - Math.round(z)) > 1e-3) g.push(`M0 ${sy(z).toFixed(1)}H${W}`);
    out.push(`<path d="${g.join("")}" stroke="#ffffff" stroke-opacity=".035" stroke-width="1"/>`);
  }
  const G1 = [];
  const step1 = view.s < 14 ? 5 : 1;
  for (let x = Math.ceil(wx0 / step1) * step1; x <= wx1; x += step1) G1.push(`M${sx(x).toFixed(1)} 0V${H}`);
  for (let z = Math.ceil(wz0 / step1) * step1; z <= wz1; z += step1) G1.push(`M0 ${sy(z).toFixed(1)}H${W}`);
  out.push(`<path d="${G1.join("")}" stroke="#ffffff" stroke-opacity=".08" stroke-width="1"/>`);
  // seen floor
  const fp = graph.room?.floor_polygon || [];
  if (fp.length >= 3) {
    out.push(`<polygon points="${fp.map((p) => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ")}" fill="#7b83ff" fill-opacity="${bg && $("v-bg").checked ? 0.06 : 0.1}" stroke="#7b83ff" stroke-opacity=".55" stroke-width="1.5" stroke-dasharray="5 4"/>`);
  }
  // camera path
  if ($("v-cams").checked && cameras.length > 1) {
    out.push(`<polyline points="${cameras.map((p) => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ")}" fill="none" stroke="#5aa9ff" stroke-opacity=".6" stroke-width="1.2"/>`);
  }
  // walls
  const walls = graph.room?.walls || [];
  const ww = Math.max(3, 0.1 * view.s);
  walls.forEach((w, i) => {
    const selc = i === selWall;
    out.push(`<line x1="${sx(w.a[0])}" y1="${sy(w.a[1])}" x2="${sx(w.b[0])}" y2="${sy(w.b[1])}" stroke="${selc ? "#7b83ff" : "#d7dbe3"}" stroke-width="${ww}" stroke-linecap="square"/>`);
    if (selc || tool === "wall") {
      for (const p of [w.a, w.b]) out.push(`<rect x="${sx(p[0]) - 5}" y="${sy(p[1]) - 5}" width="10" height="10" rx="2" fill="#0d0e11" stroke="#7b83ff" stroke-width="2"/>`);
    }
  });
  // doors / windows
  for (const a of graph.architecture || []) {
    if (!a.center) continue;
    const x = sx(a.center[0]), y = sy(a.center[2]);
    const col = a.label === "window" ? "#5aa9ff" : "#34c77b";
    out.push(`<g><circle cx="${x}" cy="${y}" r="6" fill="${col}" stroke="#0d0e11" stroke-width="2"/><text x="${x + 9}" y="${y + 4}" font-size="11" fill="${col}">${esc(a.label)}</text></g>`);
  }
  // objects (big first so small things on desks stay on top)
  const vis = visibleObjects().slice().sort((a, b) => b.size[0] * b.size[2] - a.size[0] * a.size[2] || bottom(a) - bottom(b));
  const showLabels = $("v-labels").checked;
  for (const o of vis) {
    const C = corners(o).map((p) => [sx(p[0]), sy(p[1])]);
    const col = colourOf(o.label);
    const isSel = sel.has(o.id);
    const raised = bottom(o) > 0.05;
    out.push(`<polygon points="${C.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ")}" fill="${col}" fill-opacity="${isSel ? 0.38 : raised ? 0.26 : 0.18}" stroke="${isSel ? "#ffffff" : col}" stroke-width="${isSel ? 2 : 1.3}"${o.added ? ' stroke-dasharray="4 3"' : ""}/>`);
    if (o.facing != null) {
      const a = -(o.yaw || 0) + o.facing * Math.PI / 2;
      const fx = Math.sin(a), fz = Math.cos(a);
      const L = Math.max(o.size[0], o.size[2]) / 2;
      const cx = sx(o.center[0]), cy = sy(o.center[2]);
      const ex = cx + fx * L * view.s * 0.9, ey = cy + fz * L * view.s * 0.9;
      out.push(`<line x1="${cx}" y1="${cy}" x2="${ex}" y2="${ey}" stroke="${col}" stroke-width="2"/><circle cx="${ex}" cy="${ey}" r="3" fill="${col}"/>`);
    }
    const wpx = Math.min(o.size[0], o.size[2]) * view.s;
    if (showLabels && (wpx > 26 || isSel)) {
      const fs = clamp(wpx / 5, 9, 12);
      out.push(`<text x="${sx(o.center[0])}" y="${sy(o.center[2]) + fs / 3}" text-anchor="middle" font-size="${fs}" fill="#eceef2" stroke="#0d0e11" stroke-width="3" paint-order="stroke">${esc(o.label)}</text>`);
    }
  }
  // selection handles (single object)
  if (sel.size === 1 && tool === "select") {
    const o = byId([...sel][0]);
    if (o && !hidden.has(o.id)) for (const h of handles(o)) {
      if (h.kind === "rot") out.push(`<line x1="${h.from[0]}" y1="${h.from[1]}" x2="${h.x}" y2="${h.y}" stroke="#ffffff" stroke-opacity=".6"/><circle cx="${h.x}" cy="${h.y}" r="6" fill="#7b83ff" stroke="#ffffff" stroke-width="2"/>`);
      else out.push(`<rect x="${h.x - 4.5}" y="${h.y - 4.5}" width="9" height="9" rx="2" fill="#ffffff" stroke="#7b83ff" stroke-width="2"/>`);
    }
  }
  // floor vertices
  if (tool === "floor" && fp.length) {
    fp.forEach((p, i) => out.push(`<circle cx="${sx(p[0])}" cy="${sy(p[1])}" r="${i === selVert ? 7 : 5}" fill="${i === selVert ? "#7b83ff" : "#0d0e11"}" stroke="#7b83ff" stroke-width="2"/>`));
  }
  // wall being drawn
  if (tool === "wall" && wallStart && hover) {
    const b = wallEnd(hover);
    out.push(`<line x1="${sx(wallStart[0])}" y1="${sy(wallStart[1])}" x2="${sx(b[0])}" y2="${sy(b[1])}" stroke="#7b83ff" stroke-width="${ww}" stroke-opacity=".7"/>`);
    out.push(`<text x="${sx(b[0]) + 10}" y="${sy(b[1]) - 10}" font-size="12" fill="#eceef2" stroke="#0d0e11" stroke-width="3" paint-order="stroke">${Math.hypot(b[0] - wallStart[0], b[1] - wallStart[1]).toFixed(2)} m</text>`);
  }
  // box select
  if (drag?.kind === "box") {
    const [a, b] = [drag.start, drag.cur];
    out.push(`<rect x="${Math.min(sx(a[0]), sx(b[0]))}" y="${Math.min(sy(a[1]), sy(b[1]))}" width="${Math.abs(sx(a[0]) - sx(b[0]))}" height="${Math.abs(sy(a[1]) - sy(b[1]))}" fill="#7b83ff" fill-opacity=".1" stroke="#7b83ff" stroke-dasharray="4 3"/>`);
  }
  // scale bar
  const L = niceStep(120);
  const lp = L * view.s;
  out.push(`<g transform="translate(${W - lp - 24},${H - 22})"><path d="M0 -6V0H${lp}V-6" fill="none" stroke="#a4aab6" stroke-width="1.5"/><text x="${lp / 2}" y="-9" text-anchor="middle" font-size="11" fill="#a4aab6">${L >= 1 ? `${L} m` : `${Math.round(L * 100)} cm`}</text></g>`);
  svg.innerHTML = out.join("");
  if (hover) $("status").textContent = `x ${hover[0].toFixed(2)} m · z ${hover[1].toFixed(2)} m · ${Math.round(view.s)} px/m`;
}

function handles(o) {
  const { ux, uz } = axes(o);
  const [w, , d] = o.size;
  const c = [o.center[0], o.center[2]];
  const P = (a, b) => [sx(c[0] + ux[0] * a * w / 2 + uz[0] * b * d / 2), sy(c[1] + ux[1] * a * w / 2 + uz[1] * b * d / 2)];
  const hs = [];
  for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]]) {
    const [x, y] = P(a, b);
    hs.push({ kind: "size", a, b, x, y });
  }
  const topMid = P(0, -1);
  const off = 26;
  hs.push({ kind: "rot", from: topMid, x: topMid[0] - uz[0] * off, y: topMid[1] - uz[1] * off });
  return hs;
}

// ── panels ──────────────────────────────────────────────────────────────────
function renderChrome() {
  $("btn-undo").disabled = !undoStack.length;
  $("btn-redo").disabled = !redoStack.length;
  $("btn-save").disabled = !dirty || saving || !editable;
  const st = $("save-state");
  st.className = `badge ${saving ? "run" : dirty ? "warn" : "muted"}`;
  st.textContent = saving ? "Saving…" : dirty ? "Unsaved" : "Saved";
  const pb = $("btn-primary");
  pb.disabled = !graph || !editable || saving || jobState === "running" || jobState === "queued";
  pb.textContent = jobState === "review" ? "Approve & build" : "Rebuild 3D from this layout";
  pb.title = jobState === "running" || jobState === "queued" ? "A job is running for this space" : "";
}

let searchQ = "";
const openGroups = new Set();
function renderPanels() { renderOutliner(); renderChecks(); renderInspector(); }

function renderOutliner() {
  const os = objects();
  $("obj-count").textContent = os.length;
  const q = searchQ.toLowerCase();
  const groups = new Map();
  for (const o of os) {
    if (q && !o.label.toLowerCase().includes(q) && !o.id.toLowerCase().includes(q)) continue;
    if (!groups.has(o.label)) groups.set(o.label, []);
    groups.get(o.label).push(o);
  }
  const eye = (h) => h
    ? `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 3l18 18"/><path d="M10.6 6.1A10 10 0 0 1 12 6c6 0 9.5 6 9.5 6a17 17 0 0 1-3 3.6M6.6 6.6A17 17 0 0 0 2.5 12S6 18 12 18a9.7 9.7 0 0 0 5.4-1.6"/></svg>`
    : `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M2.5 12S6 6 12 6s9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6z"/><circle cx="12" cy="12" r="2.5"/></svg>`;
  const html = [...groups.entries()].sort((a, b) => b[1].length - a[1].length || a[0].localeCompare(b[0])).map(([label, list]) => {
    const open = q || openGroups.has(label) || list.some((o) => sel.has(o.id));
    return `<details class="le-group" data-label="${esc(label)}"${open ? " open" : ""}><summary><svg class="chev" viewBox="0 0 10 10"><path d="M3 1l4 4-4 4" fill="none" stroke="currentColor" stroke-width="1.6"/></svg><span class="dot" style="background:${colourOf(label)}"></span>${esc(label)}<span class="cnt">${list.length}</span></summary>
      ${list.map((o) => `<div class="le-item${sel.has(o.id) ? " sel" : ""}${hidden.has(o.id) ? " hid" : ""}" data-id="${esc(o.id)}" role="treeitem" aria-selected="${sel.has(o.id)}"><span>${esc(o.label)}</span><span class="id">${esc(o.id)}</span>${o.added ? '<span class="flag">new</span>' : o.edited ? '<span class="flag">edited</span>' : ""}<button class="eye" data-eye="${esc(o.id)}" title="${hidden.has(o.id) ? "Show" : "Hide"}" aria-label="${hidden.has(o.id) ? "Show" : "Hide"} ${esc(o.id)}">${eye(hidden.has(o.id))}</button></div>`).join("")}
    </details>`;
  }).join("");
  $("outliner").innerHTML = html || `<div class="le-none">${os.length ? "No objects match." : "No objects in this plan yet."}</div>`;
}
$("outliner").addEventListener("click", (e) => {
  const eyeBtn = e.target.closest("[data-eye]");
  if (eyeBtn) {
    const id = eyeBtn.dataset.eye;
    hidden.has(id) ? hidden.delete(id) : hidden.add(id);
    renderOutliner(); redraw();
    return;
  }
  const it = e.target.closest(".le-item");
  if (it) {
    const id = it.dataset.id;
    if (e.shiftKey) sel.has(id) ? sel.delete(id) : sel.add(id); else sel = new Set([id]);
    selWall = selVert = -1;
    renderPanels(); focusOn([id]); scheduleCheckImage();
  }
});
$("outliner").addEventListener("toggle", (e) => {
  const d = e.target;
  if (d.classList?.contains("le-group")) d.open ? openGroups.add(d.dataset.label) : openGroups.delete(d.dataset.label);
}, true);
$("search").addEventListener("input", (e) => { searchQ = e.target.value.trim(); renderOutliner(); });

// ── checks ──────────────────────────────────────────────────────────────────
const SAME_KIND = [["chair", "office chair", "armchair"], ["table", "desk", "coffee table"], ["cabinet", "wardrobe", "shelf", "bookshelf"],
  ["monitor", "television"], ["bag", "backpack"]];
const sameKind = (a, b) => a === b || SAME_KIND.some((g) => g.includes(a) && g.includes(b));
function computeChecks() {
  const out = [];
  const os = objects();
  const ids = new Set(os.map((o) => o.id));
  for (let i = 0; i < os.length; i++) for (let j = i + 1; j < os.length; j++) {
    const a = os[i], b = os[j];
    if (!sameKind(a.label, b.label)) continue;
    if (Math.hypot(a.center[0] - b.center[0], a.center[2] - b.center[2]) > (Math.max(...a.size) + Math.max(...b.size))) continue;
    if (Math.min(top(a), top(b)) - Math.max(bottom(a), bottom(b)) < 0.02) continue;   // stacked, not overlapping
    const f = overlapFrac(a, b);
    if (f > 0.25) out.push({ sev: "warn", ids: [a.id, b.id], text: `${a.label} ${a.id} and ${b.id} overlap ${Math.round(f * 100)}% — likely one object seen twice` });
  }
  const walls = graph.room?.walls || [];
  for (const o of os) for (const w of walls) {
    if (wallHitsObject(w, o)) { out.push({ sev: "err", ids: [o.id], text: `${o.label} ${o.id} goes through a wall` }); break; }
  }
  const fp = graph.room?.floor_polygon || [];
  if (fp.length >= 3) for (const o of os) {
    if (!pointInPoly([o.center[0], o.center[2]], fp)) out.push({ sev: "info", ids: [o.id], text: `${o.label} ${o.id} is outside the seen floor` });
  }
  for (const o of os) {
    if (FLOOR_STANDING.has(o.label) && bottom(o) > 0.05 && o.support !== "wall") out.push({ sev: "warn", ids: [o.id], text: `${o.label} ${o.id} floats ${Math.round(bottom(o) * 100)} cm above the floor` });
    if (o.support && !["floor", "air", "wall"].includes(o.support) && !ids.has(o.support)) out.push({ sev: "err", ids: [o.id], text: `${o.label} ${o.id} stands on ${o.support}, which no longer exists` });
    const h = o.size[1];
    if (/chair/.test(o.label) && h > 1.3) out.push({ sev: "warn", ids: [o.id], text: `${o.label} ${o.id} is ${h.toFixed(2)} m tall` });
    if (/chair/.test(o.label) && h < 0.4) out.push({ sev: "warn", ids: [o.id], text: `${o.label} ${o.id} is only ${Math.round(h * 100)} cm tall` });
    if ((o.label === "table" || o.label === "desk") && top(o) < 0.5) out.push({ sev: "warn", ids: [o.id], text: `${o.label} ${o.id} top is only ${Math.round(top(o) * 100)} cm high` });
    if (Math.max(...o.size) > 6) out.push({ sev: "warn", ids: [o.id], text: `${o.label} ${o.id} is ${Math.max(...o.size).toFixed(1)} m long` });
  }
  return out;
}
function renderChecks() {
  const cs = graph ? computeChecks() : [];
  $("check-count").textContent = cs.length;
  $("check-count").className = `badge ${cs.some((c) => c.sev === "err") ? "fail" : cs.length ? "warn" : "ok"}`;
  $("checks").innerHTML = cs.length
    ? cs.map((c, i) => `<div class="le-check" data-i="${i}" role="button" tabindex="0"><span class="sev ${c.sev}"></span><span>${esc(c.text)}</span></div>`).join("")
    : `<div class="le-none">No problems found.</div>`;
  $("checks")._checks = cs;
}
$("checks").addEventListener("click", (e) => {
  const row = e.target.closest(".le-check");
  if (!row) return;
  const c = $("checks")._checks[+row.dataset.i];
  sel = new Set(c.ids); selWall = selVert = -1;
  renderPanels(); focusOn(c.ids); scheduleCheckImage();
});

// ── inspector ───────────────────────────────────────────────────────────────
const LABELS = new Set(Object.keys(DEFAULT_SIZE));
function renderInspector() {
  const el = $("inspector");
  $("labels").innerHTML = [...new Set([...LABELS, ...objects().map((o) => o.label)])].sort().map((l) => `<option value="${esc(l)}"></option>`).join("");
  if (!graph) { el.innerHTML = ""; return; }
  if (selWall >= 0) {
    const w = graph.room.walls[selWall];
    el.innerHTML = `<div class="ins"><div class="ins-head"><h3>Wall</h3><span class="id">#${selWall + 1}</span></div>
      <dl class="meta"><dt>Length</dt><dd>${Math.hypot(w.b[0] - w.a[0], w.b[1] - w.a[1]).toFixed(2)} m</dd><dt>From</dt><dd>${w.a.map((v) => v.toFixed(2)).join(", ")}</dd><dt>To</dt><dd>${w.b.map((v) => v.toFixed(2)).join(", ")}</dd></dl>
      <label class="f">Height (cm)<input class="input" id="wall-h" type="number" step="1" value="${Math.round((w.height || 2.6) * 100)}"></label>
      <div class="row"><button class="btn sm danger" id="wall-del">Delete wall</button></div>
      <p class="note">Drag the end handles to move them; drag the wall to move it. Walls are built only where they are drawn — nothing is invented in unseen space.</p></div>`;
    $("wall-h").addEventListener("change", (e) => { begin(); w.height = clamp(+e.target.value / 100, 0.3, 6); graph.room.edited = true; changed(); });
    $("wall-del").addEventListener("click", deleteSelection);
    return;
  }
  if (!sel.size) {
    const room = graph.room || {};
    el.innerHTML = `<div class="ins"><h3>Plan</h3>
      <dl class="meta"><dt>Objects</dt><dd>${objects().length}</dd><dt>Observed walls</dt><dd>${(room.walls || []).length}</dd>
      <dt>Seen floor</dt><dd>${room.floor_area ?? "—"} m²</dd><dt>Ceiling</dt><dd>${room.ceiling ? `${room.ceiling_height} m` : "not seen (open top)"}</dd>
      ${graph.frame?.scale_calibration ? `<dt>Scale check</dt><dd>×${graph.frame.scale_calibration.factor}</dd>` : ""}</dl>
      <p class="note">Select an object to edit it, or use the tools on the left of the plan. Every object you change is <b>locked</b>: the 3D builder places it exactly as drawn instead of re-fitting it to the video.</p>
      <p class="note">The scan photo underneath is the capture seen from above — line objects up with it.</p></div>`;
    return;
  }
  if (sel.size > 1) {
    const list = [...sel].map(byId).filter(Boolean);
    el.innerHTML = `<div class="ins"><div class="ins-head"><h3>${list.length} objects</h3></div>
      <p class="note">${esc([...new Set(list.map((o) => o.label))].join(", "))}</p>
      <div class="row"><button class="btn sm" id="ins-dup">Duplicate</button><button class="btn sm danger" id="ins-del">Delete</button></div>
      <p class="note">Drag to move them together, arrows to nudge, <kbd>R</kbd> to rotate each by 90°.</p></div>`;
    $("ins-dup").addEventListener("click", duplicateSelection);
    $("ins-del").addEventListener("click", deleteSelection);
    return;
  }
  const o = byId([...sel][0]);
  if (!o) { el.innerHTML = ""; return; }
  const supports = objects().filter((x) => x.id !== o.id && x.size[0] * x.size[2] > 0.05).sort((a, b) => a.id.localeCompare(b.id));
  const yawDeg = ((((o.yaw || 0) * DEG) % 360) + 360) % 360;
  el.innerHTML = `<div class="ins">
    <div class="ins-head"><span class="dot" style="background:${colourOf(o.label)}"></span><h3>${esc(o.label)}</h3><span class="id">${esc(o.id)}</span>
      ${o.locked ? '<span class="badge muted" title="Placed exactly as drawn">locked</span>' : ""}</div>
    <label class="f">Label<input class="input txt" id="f-label" list="labels" value="${esc(o.label)}"></label>
    <div class="ins-grid">
      <label class="f">X (m)<input class="input" id="f-x" type="number" step="0.01" value="${o.center[0].toFixed(3)}"></label>
      <label class="f">Z (m)<input class="input" id="f-z" type="number" step="0.01" value="${o.center[2].toFixed(3)}"></label>
      <label class="f">Elevation (cm)<input class="input" id="f-b" type="number" step="1" value="${Math.round(bottom(o) * 100)}"></label>
    </div>
    <div class="ins-grid">
      <label class="f">Width (cm)<input class="input" id="f-w" type="number" step="1" min="1" value="${Math.round(o.size[0] * 100)}"></label>
      <label class="f">Depth (cm)<input class="input" id="f-d" type="number" step="1" min="1" value="${Math.round(o.size[2] * 100)}"></label>
      <label class="f">Height (cm)<input class="input" id="f-h" type="number" step="1" min="1" value="${Math.round(o.size[1] * 100)}"></label>
    </div>
    <div class="ins-grid two">
      <label class="f">Rotation (°)<input class="input" id="f-yaw" type="number" step="0.5" value="${yawDeg.toFixed(1)}"></label>
      <label class="f">Stands on<select class="input" id="f-sup">
        <option value="floor"${o.support === "floor" ? " selected" : ""}>floor</option>
        <option value="air"${o.support === "air" ? " selected" : ""}>nothing (raised)</option>
        <option value="wall"${o.support === "wall" ? " selected" : ""}>wall-mounted</option>
        ${supports.map((s) => `<option value="${esc(s.id)}"${o.support === s.id ? " selected" : ""}>${esc(s.label)} ${esc(s.id)}</option>`).join("")}
        ${o.support && !["floor", "air", "wall"].includes(o.support) && !byId(o.support) ? `<option value="${esc(o.support)}" selected>${esc(o.support)} (missing)</option>` : ""}
      </select></label>
    </div>
    <div class="f"><span style="font-size:11px;color:var(--text-3)">Front faces</span>
      <div class="seg4">${[0, 1, 2, 3].map((f) => `<button data-facing="${f}" aria-pressed="${o.facing === f}" title="Generated asset's front direction">${f * 90}°</button>`).join("")}</div></div>
    <label class="chk"><input type="checkbox" id="f-static"${o.static ? " checked" : ""}> Fixed in place (no physics)</label>
    <div class="row"><button class="btn sm" id="ins-dup">Duplicate</button><button class="btn sm danger" id="ins-del">Delete</button>
      ${o.locked ? '<button class="btn sm ghost" id="ins-unlock" title="Let the builder re-fit it to the video">Unlock</button>' : ""}</div>
    <dl class="meta"><dt>Seen in</dt><dd>${o.views ?? 0} frames</dd>${o.detection_rate != null ? `<dt>Detection rate</dt><dd>${Math.round(o.detection_rate * 100)}%</dd>` : ""}
      ${o.score != null ? `<dt>Confidence</dt><dd>${(+o.score).toFixed(2)}</dd>` : ""}<dt>Top</dt><dd>${top(o).toFixed(2)} m</dd></dl>
    <h3>Reference</h3>
    ${(o.best_views || []).length ? `<div class="refs">${o.best_views.slice(0, 4).map((v) => {
      const f = String(v.file || "").replace(/^views\//, "");
      return `<img src="${esc(viewsBase + f.replace(/\.png$/, "_ctx.jpg"))}" alt="${esc(o.label)} in frame ${esc(v.frame)}" loading="lazy" onerror="this.onerror=null;this.src='${esc(viewsBase + f)}'">`;
    }).join("")}</div>` : `<p class="note">${o.added ? "Added by hand — no video reference. The builder generates it from its label." : "No video crops for this object."}</p>`}
    <div class="refcheck" id="refcheck"></div>
    <p class="note">The box above, as currently drawn, projected into the video frames that saw it — the outline should hug the object.</p>
  </div>`;
  const num = (id) => +$(id).value;
  const edit = (fn) => { begin(); fn(); markEdited(o); changed(); };
  $("f-label").addEventListener("change", (e) => { const v = e.target.value.trim(); if (v) edit(() => (o.label = v)); });
  $("f-x").addEventListener("change", () => edit(() => (o.center[0] = num("f-x"))));
  $("f-z").addEventListener("change", () => edit(() => (o.center[2] = num("f-z"))));
  $("f-b").addEventListener("change", () => edit(() => setBottom(o, num("f-b") / 100)));
  $("f-w").addEventListener("change", () => edit(() => (o.size[0] = Math.max(0.01, num("f-w") / 100))));
  $("f-d").addEventListener("change", () => edit(() => (o.size[2] = Math.max(0.01, num("f-d") / 100))));
  $("f-h").addEventListener("change", () => edit(() => { const b = bottom(o); o.size[1] = Math.max(0.01, num("f-h") / 100); setBottom(o, b); }));
  $("f-yaw").addEventListener("change", () => edit(() => (o.yaw = num("f-yaw") / DEG)));
  $("f-sup").addEventListener("change", (e) => edit(() => setSupport(o, e.target.value)));
  $("f-static").addEventListener("change", (e) => edit(() => (o.static = e.target.checked)));
  el.querySelectorAll("[data-facing]").forEach((b) => b.addEventListener("click", () => edit(() => (o.facing = +b.dataset.facing))));
  $("ins-dup").addEventListener("click", duplicateSelection);
  $("ins-del").addEventListener("click", deleteSelection);
  $("ins-unlock")?.addEventListener("click", () => { begin(); o.locked = false; changed(); });
  showCheckImage(o);
}
function setSupport(o, v) {
  o.support = v;
  if (v === "floor") { setBottom(o, 0); delete o.support_top; }
  else if (!["air", "wall"].includes(v)) {
    const s = byId(v);
    if (s) { o.support_top = +top(s).toFixed(4); setBottom(o, top(s)); }
  } else delete o.support_top;
}

// check-against-video image (debounced; reflects the current, possibly unsaved box)
let checkTimer = null, checkKey = "";
function checkUrl(o) {
  const q = new URLSearchParams({ cx: o.center[0].toFixed(4), cy: o.center[1].toFixed(4), cz: o.center[2].toFixed(4),
    w: o.size[0].toFixed(4), h: o.size[1].toFixed(4), d: o.size[2].toFixed(4), yaw: (o.yaw || 0).toFixed(5) });
  return backend(`/api/spaces/${encodeURIComponent(sceneId)}/layout/check/${encodeURIComponent(o.id)}.jpg?${q}`);
}
function showCheckImage(o) {
  const box = $("refcheck");
  if (!box) return;
  if (o.added && !(o.best_views || []).length) { box.innerHTML = ""; return; }
  const url = checkUrl(o);
  if (url === checkKey && box.querySelector("img")) return;
  checkKey = url;
  box.innerHTML = `<span class="spinner"></span>`;
  const img = new Image();
  img.alt = `${o.label} box projected into the video`;
  img.onload = () => { if (checkKey === url) { box.innerHTML = ""; box.appendChild(img); } };
  img.onerror = () => { if (checkKey === url) box.innerHTML = `<div class="err">Video check not available for this space yet.</div>`; };
  img.src = url;
}
function scheduleCheckImage() {
  clearTimeout(checkTimer);
  checkTimer = setTimeout(() => { if (sel.size === 1) { const o = byId([...sel][0]); if (o) showCheckImage(o); } }, 600);
}

// ── operations ──────────────────────────────────────────────────────────────
function nextId() {
  let n = 1;
  const ids = new Set(objects().map((o) => o.id));
  while (ids.has(`u${String(n).padStart(3, "0")}`)) n++;
  return `u${String(n).padStart(3, "0")}`;
}
function deleteSelection() {
  if (selWall >= 0) { begin(); graph.room.walls.splice(selWall, 1); graph.room.edited = true; selWall = -1; changed(); return; }
  if (selVert >= 0 && tool === "floor") {
    const fp = graph.room.floor_polygon;
    if (fp.length <= 3) return toast("A floor outline needs at least 3 corners");
    begin(); fp.splice(selVert, 1); graph.room.edited = true; selVert = -1; recomputeFloorArea(); changed(); return;
  }
  if (!sel.size) return;
  begin();
  const gone = new Set(sel);
  graph.objects = objects().filter((o) => !gone.has(o.id));
  for (const o of graph.objects) if (gone.has(o.support)) { o.support = "air"; markEdited(o); }
  sel.clear();
  changed();
}
function duplicateSelection() {
  if (!sel.size) return;
  begin();
  const fresh = [];
  for (const id of sel) {
    const o = byId(id);
    if (!o) continue;
    const c = JSON.parse(JSON.stringify(o));
    c.id = nextId();
    c.center[0] += 0.25; c.center[2] += 0.25;
    Object.assign(c, { added: true, edited: true, locked: true, copy_of: o.copy_of || o.id, views: 0, frames: [] });
    updateFootprint(c);
    graph.objects.push(c);
    fresh.push(c.id);
  }
  sel = new Set(fresh);
  changed();
}
function rotateSelection(delta) {
  if (!sel.size) return;
  begin();
  for (const id of sel) { const o = byId(id); o.yaw = (o.yaw || 0) + delta; markEdited(o); }
  changed();
}
function nudge(dx, dz) {
  if (!sel.size) return;
  begin();
  for (const id of sel) { const o = byId(id); o.center[0] = snapCm(o.center[0] + dx); o.center[2] = snapCm(o.center[2] + dz); markEdited(o); }
  changed();
}
function recomputeFloorArea() {
  const fp = graph.room.floor_polygon;
  graph.room.floor_area = +Math.abs(polyArea(fp)).toFixed(2);
}
function addObjectAt(p) {
  const label = ($("add-label").value || "object").trim();
  const size = (DEFAULT_SIZE[label] || [0.5, 0.5, 0.5]).slice();
  begin();
  const o = { id: nextId(), label, center: [snapCm(p[0]), size[1] / 2, snapCm(p[1])], size, yaw: 0, support: "floor",
    views: 0, best_views: [], frames: [], static: false, added: true, edited: true, locked: true, score: 1 };
  if (!FLOOR_STANDING.has(label)) {   // small things land on what is under them (a desk)
    const under = visibleObjects().filter((s) => inside(s, p) && top(s) < 1.6 && s.size[0] * s.size[2] > 0.08)
      .sort((a, b) => top(b) - top(a))[0];
    if (under) { o.support = under.id; o.support_top = +top(under).toFixed(4); setBottom(o, top(under)); o.yaw = under.yaw || 0; }
  }
  updateFootprint(o);
  graph.objects.push(o);
  sel = new Set([o.id]);
  changed();
}
function wallEnd(p) {   // snap the free end to existing wall endpoints, else to axis-aligned
  const walls = graph.room?.walls || [];
  for (const w of walls) for (const q of [w.a, w.b]) if (Math.hypot(q[0] - p[0], q[1] - p[1]) * view.s < 10) return q.slice();
  if (wallStart) {
    const dx = p[0] - wallStart[0], dz = p[1] - wallStart[1];
    const ang = Math.atan2(dz, dx);
    const k = Math.round(ang / (Math.PI / 2)) * (Math.PI / 2);
    if (Math.abs(ang - k) < 4 / DEG) { const L = Math.hypot(dx, dz); return [snapCm(wallStart[0] + Math.cos(k) * L), snapCm(wallStart[1] + Math.sin(k) * L)]; }
  }
  return [snapCm(p[0]), snapCm(p[1])];
}
function wallSnapStart(p) {
  for (const w of graph.room?.walls || []) for (const q of [w.a, w.b]) if (Math.hypot(q[0] - p[0], q[1] - p[1]) * view.s < 10) return q.slice();
  return [snapCm(p[0]), snapCm(p[1])];
}

// ── pointer interaction ─────────────────────────────────────────────────────
function hitObject(p) {
  const cands = visibleObjects().filter((o) => inside(o, p, 3 / view.s));
  if (!cands.length) return null;
  // smallest footprint wins (a keyboard on a desk), then the higher one
  cands.sort((a, b) => a.size[0] * a.size[2] - b.size[0] * b.size[2] || top(b) - top(a));
  return cands[0];
}
function hitHandle(ev) {
  if (sel.size !== 1 || tool !== "select") return null;
  const o = byId([...sel][0]);
  if (!o || hidden.has(o.id)) return null;
  const r = svg.getBoundingClientRect();
  const x = ev.clientX - r.left, y = ev.clientY - r.top;
  for (const h of handles(o)) if (Math.hypot(h.x - x, h.y - y) < 9) return { o, h };
  return null;
}
function hitWall(p) {
  const walls = graph.room?.walls || [];
  let best = -1, bd = 8 / view.s + 0.05;
  walls.forEach((w, i) => { const d = segDist(p, w.a, w.b); if (d < bd) { bd = d; best = i; } });
  return best;
}
function hitWallEnd(p) {
  const walls = graph.room?.walls || [];
  for (let i = 0; i < walls.length; i++) for (const k of ["a", "b"]) {
    if (Math.hypot(walls[i][k][0] - p[0], walls[i][k][1] - p[1]) * view.s < 9) return { i, k };
  }
  return null;
}
function hitVertex(p) {
  const fp = graph.room?.floor_polygon || [];
  for (let i = 0; i < fp.length; i++) if (Math.hypot(fp[i][0] - p[0], fp[i][1] - p[1]) * view.s < 9) return i;
  return -1;
}

svg.addEventListener("pointerdown", (ev) => {
  if (!graph) return;
  svg.focus();
  svg.setPointerCapture(ev.pointerId);
  const p = toWorld(ev);
  if (ev.button === 1 || ev.button === 2 || spaceDown) { drag = { kind: "pan", sx: ev.clientX, sy: ev.clientY, tx: view.tx, ty: view.ty }; svg.classList.add("panning"); return; }
  if (!editable && tool !== "select") return;
  if (tool === "add") { addObjectAt(p); return; }
  if (tool === "wall") {
    const end = hitWallEnd(p);
    if (!wallStart && end && selWall === end.i) { begin(); drag = { kind: "wallEnd", ...end, moved: false }; return; }
    if (!wallStart) { wallStart = wallSnapStart(p); redraw(); return; }
    const b = wallEnd(p);
    if (Math.hypot(b[0] - wallStart[0], b[1] - wallStart[1]) > 0.05) {
      begin();
      graph.room.walls = graph.room.walls || [];
      graph.room.walls.push({ a: wallStart, b, height: graph.room.ceiling_height || 2.6, added: true });
      graph.room.edited = true;
      selWall = graph.room.walls.length - 1;
      changed();
    }
    wallStart = ev.shiftKey ? b : null;   // Shift keeps chaining walls
    redraw();
    return;
  }
  if (tool === "floor") {
    const vi = hitVertex(p);
    if (vi >= 0) { selVert = vi; begin(); drag = { kind: "vertex", i: vi, moved: false }; redraw(); renderInspector(); return; }
    selVert = -1;
    drag = { kind: "pan", sx: ev.clientX, sy: ev.clientY, tx: view.tx, ty: view.ty };
    svg.classList.add("panning");
    redraw();
    return;
  }
  // select tool
  const hh = hitHandle(ev);
  if (hh) {
    begin();
    const o = hh.o;
    if (hh.h.kind === "rot") {
      const a0 = Math.atan2(p[1] - o.center[2], p[0] - o.center[0]);
      drag = { kind: "rot", o, a0, yaw0: o.yaw || 0, moved: false };
    } else {
      const { ux, uz } = axes(o);
      const F = [o.center[0] - ux[0] * hh.h.a * o.size[0] / 2 - uz[0] * hh.h.b * o.size[2] / 2,
        o.center[2] - ux[1] * hh.h.a * o.size[0] / 2 - uz[1] * hh.h.b * o.size[2] / 2];
      drag = { kind: "size", o, a: hh.h.a, b: hh.h.b, F, w0: o.size[0], d0: o.size[2], c0: [o.center[0], o.center[2]], moved: false };
    }
    return;
  }
  const we = selWall >= 0 ? hitWallEnd(p) : null;
  if (we && we.i === selWall) { begin(); drag = { kind: "wallEnd", ...we, moved: false }; return; }
  const o = hitObject(p);
  if (o) {
    if (ev.shiftKey) { sel.has(o.id) ? sel.delete(o.id) : sel.add(o.id); renderPanels(); redraw(); return; }
    if (!sel.has(o.id)) sel = new Set([o.id]);
    selWall = -1;
    begin();
    drag = { kind: "move", start: p, orig: [...sel].map((id) => { const x = byId(id); return [x, x.center[0], x.center[2]]; }), moved: false };
    renderPanels(); redraw(); scheduleCheckImage();
    return;
  }
  const wi = hitWall(p);
  if (wi >= 0) {
    sel.clear(); selWall = wi;
    begin();
    const w = graph.room.walls[wi];
    drag = { kind: "wallMove", start: p, a: w.a.slice(), b: w.b.slice(), w, moved: false };
    renderPanels(); redraw();
    return;
  }
  if (ev.shiftKey) { drag = { kind: "box", start: p, cur: p, add: new Set(sel) }; return; }
  // empty space: pan; a click without movement clears the selection
  drag = { kind: "pan", sx: ev.clientX, sy: ev.clientY, tx: view.tx, ty: view.ty, clear: true };
  svg.classList.add("panning");
});

svg.addEventListener("pointermove", (ev) => {
  if (!graph) return;
  const p = toWorld(ev);
  hover = p;
  if (!drag) { if (tool === "wall" || $("status")) redraw(); return; }
  const free = ev.altKey;
  const snap = (v) => (free ? v : snapCm(v));
  switch (drag.kind) {
    case "pan":
      view.tx = drag.tx + (ev.clientX - drag.sx);
      view.ty = drag.ty + (ev.clientY - drag.sy);
      if (Math.hypot(ev.clientX - drag.sx, ev.clientY - drag.sy) > 3) drag.clear = false;
      break;
    case "move": {
      const dx = p[0] - drag.start[0], dz = p[1] - drag.start[1];
      if (!drag.moved && Math.hypot(dx, dz) * view.s < 3) break;
      drag.moved = true;
      for (const [o, x0, z0] of drag.orig) { o.center[0] = snap(x0 + dx); o.center[2] = snap(z0 + dz); }
      break;
    }
    case "rot": {
      const o = drag.o;
      const a = Math.atan2(p[1] - o.center[2], p[0] - o.center[0]);
      let y = drag.yaw0 + (a - drag.a0);
      if (ev.shiftKey) y = Math.round(y / (15 / DEG)) * (15 / DEG);
      o.yaw = y;
      drag.moved = true;
      break;
    }
    case "size": {
      const o = drag.o;
      const { ux, uz } = axes(o);
      const q = [p[0] - drag.F[0], p[1] - drag.F[1]];
      let w = drag.w0, d = drag.d0;
      if (drag.a) w = Math.max(0.02, snap(drag.a * (q[0] * ux[0] + q[1] * ux[1])));
      if (drag.b) d = Math.max(0.02, snap(drag.b * (q[0] * uz[0] + q[1] * uz[1])));
      // keep the opposite edge where it was
      const offA = drag.a ? drag.a * w / 2 : 0, offB = drag.b ? drag.b * d / 2 : 0;
      const baseA = drag.a ? 0 : 1, baseB = drag.b ? 0 : 1;
      const c = [
        drag.a || drag.b ? drag.F[0] + ux[0] * offA + uz[0] * offB : o.center[0],
        drag.a || drag.b ? drag.F[1] + ux[1] * offA + uz[1] * offB : o.center[2],
      ];
      if (baseA) { c[0] += ux[0] * ((drag.c0[0] - drag.F[0]) * ux[0] + (drag.c0[1] - drag.F[1]) * ux[1]); c[1] += ux[1] * ((drag.c0[0] - drag.F[0]) * ux[0] + (drag.c0[1] - drag.F[1]) * ux[1]); }
      if (baseB) { c[0] += uz[0] * ((drag.c0[0] - drag.F[0]) * uz[0] + (drag.c0[1] - drag.F[1]) * uz[1]); c[1] += uz[1] * ((drag.c0[0] - drag.F[0]) * uz[0] + (drag.c0[1] - drag.F[1]) * uz[1]); }
      o.size[0] = w; o.size[2] = d;
      o.center[0] = c[0]; o.center[2] = c[1];
      drag.moved = true;
      break;
    }
    case "wallEnd": {
      const w = graph.room.walls[drag.i];
      const other = drag.k === "a" ? w.b : w.a;
      const saved = wallStart;
      wallStart = other;
      w[drag.k] = wallEnd(p);
      wallStart = saved;
      drag.moved = true;
      break;
    }
    case "wallMove": {
      const dx = snap(p[0] - drag.start[0]), dz = snap(p[1] - drag.start[1]);
      drag.w.a = [drag.a[0] + dx, drag.a[1] + dz];
      drag.w.b = [drag.b[0] + dx, drag.b[1] + dz];
      drag.moved = Math.hypot(dx, dz) > 0;
      break;
    }
    case "vertex":
      graph.room.floor_polygon[drag.i] = [snap(p[0]), snap(p[1])];
      drag.moved = true;
      break;
    case "box":
      drag.cur = p;
      break;
  }
  redraw();
  if (drag.kind !== "pan" && drag.kind !== "box" && drag.moved && sel.size === 1) liveInspector();
});

function finishDrag() {
  if (!drag) return;
  const d = drag;
  drag = null;
  svg.classList.remove("panning");
  if (d.kind === "pan") { if (d.clear) { sel.clear(); selWall = -1; renderPanels(); } redraw(); return; }
  if (d.kind === "box") {
    const x0 = Math.min(d.start[0], d.cur[0]), x1 = Math.max(d.start[0], d.cur[0]);
    const z0 = Math.min(d.start[1], d.cur[1]), z1 = Math.max(d.start[1], d.cur[1]);
    sel = d.add;
    for (const o of visibleObjects()) if (o.center[0] >= x0 && o.center[0] <= x1 && o.center[2] >= z0 && o.center[2] <= z1) sel.add(o.id);
    selWall = -1;
    renderPanels(); redraw();
    return;
  }
  if (!d.moved) { undoStack.pop(); redraw(); return; }   // nothing changed: drop the snapshot
  if (d.kind === "move") for (const [o] of d.orig) { markEdited(o); restackChildren(o, d); }
  if (d.kind === "rot" || d.kind === "size") markEdited(d.o);
  if (d.kind === "wallEnd" || d.kind === "wallMove") graph.room.edited = true;
  if (d.kind === "vertex") { graph.room.edited = true; recomputeFloorArea(); }
  changed();
}
function restackChildren(o, d) {
  // things standing on a moved desk move with it (unless they were moved too)
  const moved = new Set(d.orig.map(([x]) => x.id));
  const [, x0, z0] = d.orig.find(([x]) => x === o);
  const dx = o.center[0] - x0, dz = o.center[2] - z0;
  if (!dx && !dz) return;
  for (const c of objects()) if (c.support === o.id && !moved.has(c.id)) { c.center[0] = snapCm(c.center[0] + dx); c.center[2] = snapCm(c.center[2] + dz); markEdited(c); }
}
svg.addEventListener("pointerup", finishDrag);
svg.addEventListener("pointercancel", finishDrag);
svg.addEventListener("pointerleave", () => { hover = null; $("status").textContent = ""; });
svg.addEventListener("contextmenu", (e) => e.preventDefault());
svg.addEventListener("dblclick", (ev) => {
  if (tool !== "floor" || !graph) return;
  const p = toWorld(ev);
  const fp = graph.room.floor_polygon || [];
  let best = -1, bd = 10 / view.s;
  for (let i = 0; i < fp.length; i++) { const d = segDist(p, fp[i], fp[(i + 1) % fp.length]); if (d < bd) { bd = d; best = i; } }
  if (best < 0) return;
  begin();
  fp.splice(best + 1, 0, [snapCm(p[0]), snapCm(p[1])]);
  selVert = best + 1;
  graph.room.edited = true;
  recomputeFloorArea();
  changed();
});
svg.addEventListener("wheel", (ev) => {
  ev.preventDefault();
  const r = svg.getBoundingClientRect();
  const mx = ev.clientX - r.left, my = ev.clientY - r.top;
  const k = Math.exp(-ev.deltaY * (ev.deltaMode === 1 ? 0.05 : 0.0015));
  const s = clamp(view.s * k, 6, 3000);
  view.tx = mx - (mx - view.tx) * (s / view.s);
  view.ty = my - (my - view.ty) * (s / view.s);
  view.s = s;
  redraw();
}, { passive: false });
let liveT = 0;
function liveInspector() {   // keep the number fields in step while dragging (throttled)
  const now = performance.now();
  if (now - liveT < 80) return;
  liveT = now;
  const o = byId([...sel][0]);
  if (!o || !$("f-x")) return;
  $("f-x").value = o.center[0].toFixed(3);
  $("f-z").value = o.center[2].toFixed(3);
  $("f-w").value = Math.round(o.size[0] * 100);
  $("f-d").value = Math.round(o.size[2] * 100);
  $("f-yaw").value = (((((o.yaw || 0) * DEG) % 360) + 360) % 360).toFixed(1);
}

// ── tools & keys ────────────────────────────────────────────────────────────
function setTool(t) {
  tool = t;
  wallStart = null;
  document.querySelectorAll(".le-tool").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tool === t)));
  $("add-opts").hidden = t !== "add";
  svg.classList.toggle("tool-add", t === "add");
  svg.classList.toggle("tool-wall", t === "wall");
  if (t === "add") setTimeout(() => $("add-label").select(), 0);
  if (t !== "floor") selVert = -1;
  redraw();
}
document.querySelectorAll(".le-tool").forEach((b) => b.addEventListener("click", () => setTool(b.dataset.tool)));

window.addEventListener("keydown", (e) => {
  const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement?.tagName);
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key.toLowerCase() === "s") { e.preventDefault(); save(); return; }
  if (typing) { if (e.key === "Escape") document.activeElement.blur(); return; }
  if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
  if (mod && e.key.toLowerCase() === "y") { e.preventDefault(); redo(); return; }
  if (mod && e.key.toLowerCase() === "d") { e.preventDefault(); duplicateSelection(); return; }
  if (mod) return;
  if (e.key === " ") { spaceDown = true; e.preventDefault(); return; }
  const k = e.key;
  if (k === "?") { $("help").hidden = !$("help").hidden; return; }
  if (k === "Escape") { if (wallStart) wallStart = null; else if (!$("help").hidden) $("help").hidden = true; else { sel.clear(); selWall = selVert = -1; setTool("select"); renderPanels(); } redraw(); return; }
  if (k === "Delete" || k === "Backspace") { e.preventDefault(); deleteSelection(); return; }
  const step = e.shiftKey ? 0.1 : 0.01;
  if (k === "ArrowLeft") { e.preventDefault(); nudge(-step, 0); return; }
  if (k === "ArrowRight") { e.preventDefault(); nudge(step, 0); return; }
  if (k === "ArrowUp") { e.preventDefault(); nudge(0, -step); return; }
  if (k === "ArrowDown") { e.preventDefault(); nudge(0, step); return; }
  const lk = k.toLowerCase();
  if (lk === "v") setTool("select");
  else if (lk === "a") setTool("add");
  else if (lk === "w") setTool("wall");
  else if (lk === "f") setTool("floor");
  else if (lk === "r") rotateSelection(Math.PI / 2);
  else if (k === "0") fit();
});
window.addEventListener("keyup", (e) => { if (e.key === " ") spaceDown = false; });
["v-bg", "v-bg-op", "v-cams", "v-labels"].forEach((id) => $(id).addEventListener("input", redraw));
$("btn-fit").addEventListener("click", () => fit());
$("btn-undo").addEventListener("click", undo);
$("btn-redo").addEventListener("click", redo);
$("btn-help").addEventListener("click", () => ($("help").hidden = !$("help").hidden));
$("btn-save").addEventListener("click", () => save());
new ResizeObserver(() => redraw()).observe(svg);
window.addEventListener("beforeunload", (e) => { if (dirty) { e.preventDefault(); e.returnValue = ""; } });

// ── save / build ────────────────────────────────────────────────────────────
let toastTimer;
function toast(msg, ms = 3500) {
  const t = $("toast");
  t.innerHTML = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}
async function save() {
  if (!graph || !editable || saving) return false;
  if (!dirty) return true;
  saving = true; renderChrome();
  try {
    for (const o of objects()) if (o.edited) updateFootprint(o);
    await api.saveLayout(sceneId, graph);
    dirty = false;
    toast("Layout saved");
    return true;
  } catch (err) {
    toast(`Could not save: ${esc(err.message)}`, 6000);
    return false;
  } finally { saving = false; renderChrome(); }
}
$("btn-primary").addEventListener("click", async () => {
  if (jobState === "review") {
    if (!(await save())) return;
    try {
      await api.approveLayout(sceneId);
      jobState = "queued"; renderChrome();
      toast(`Layout approved — building the 3D scene. <a href="/">Follow progress</a>`, 8000);
    } catch (err) { toast(`Could not start the build: ${esc(err.message)}`, 6000); }
    return;
  }
  $("confirm").hidden = false;
  $("confirm-yes").focus();
});
$("confirm-no").addEventListener("click", () => ($("confirm").hidden = true));
$("confirm").addEventListener("mousedown", (e) => { if (e.target === $("confirm")) $("confirm").hidden = true; });
$("confirm-yes").addEventListener("click", async () => {
  $("confirm").hidden = true;
  if (!(await save())) return;
  try {
    await api.rebuild(sceneId);
    jobState = "queued"; renderChrome();
    toast(`Rebuilding the 3D scene from this layout. <a href="/">Follow progress</a>`, 8000);
  } catch (err) { toast(`Could not start the rebuild: ${esc(err.message)}`, 6000); }
});

// ── load ────────────────────────────────────────────────────────────────────
function showEmpty(title, text) {
  $("empty").hidden = false;
  $("empty").innerHTML = `<div><h2>${esc(title)}</h2><p>${text}</p><p><a class="btn sm" href="/">Back to spaces</a></p></div>`;
  $("space-sub").textContent = title;
}
async function main() {
  renderChrome();
  if (!sceneId) return showEmpty("No space selected", "Open the layout editor from a space on the dashboard.");
  await api.init();
  if (!api.online) return showEmpty("Editing needs the backend", "This is a static deployment — run the Parallax server to edit layouts.");
  let info = null;
  try { info = await api.space(sceneId); } catch { /* name is optional */ }
  if (info?.name) { $("space-name").textContent = info.name; document.title = `${info.name} · Layout · Parallax`; }
  let res;
  try { res = await api.layout(sceneId); }
  catch (err) {
    return showEmpty("No layout plan yet", /404|no plan|not found/i.test(err.message)
      ? "The layout engineer hasn't produced a plan for this space yet. It appears here once the <b>Layout engineer</b> step has run."
      : `Could not load the plan: ${esc(err.message)}`);
  }
  graph = res.graph;
  if (!graph || !Array.isArray(graph.objects)) return showEmpty("No layout plan yet", "This space has no editable plan.");
  graph.room = graph.room || {};
  graph.room.walls = graph.room.walls || [];
  graph.room.floor_polygon = graph.room.floor_polygon || [];
  graph.architecture = graph.architecture || [];
  for (const o of graph.objects) { o.yaw = o.yaw || 0; o.size = o.size.map(Number); o.center = o.center.map(Number); }
  bg = res.background ? { ...res.background, url: backend(res.background.url) } : null;
  cameras = res.cameras || [];
  viewsBase = backend(res.viewsBase || `/api/spaces/${encodeURIComponent(sceneId)}/layout/views/`);
  editable = res.editable !== false;
  jobState = res.state || info?.job?.state || null;
  if (!bg) { $("v-bg").checked = false; $("v-bg").disabled = true; $("v-bg-op").disabled = true; }
  if (!cameras.length) $("v-cams").disabled = true;
  const sub = [`${graph.objects.length} objects`, `${graph.room.walls.length} walls`, graph.room.floor_area != null ? `${graph.room.floor_area} m² floor` : null];
  if (jobState === "review") sub.unshift("Waiting for your review");
  if (!editable) sub.unshift("Read-only");
  $("space-sub").textContent = sub.filter(Boolean).join(" · ");
  renderChrome();
  renderPanels();
  requestAnimationFrame(() => fit());
  if (jobState === "review") toast("The layout engineer is done. Check the plan, fix anything wrong, then <b>Approve &amp; build</b>.", 7000);
}
main();
