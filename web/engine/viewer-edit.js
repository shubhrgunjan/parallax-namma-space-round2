// viewer-edit.js — 3D edit mode for mesh scenes: select an object, move / turn / scale it with a gizmo, hide or
// duplicate it, undo/redo, and save the result as an edits file that is applied on top of scene.glb whenever the
// space is opened (works for every compositional scene, old or new).
//
// edits.json = {version: 1, nodes: {<node>: {matrix: [16] (local, about pivot), hidden, pivot: [x, y, z]}},
//               added: [{source, name, matrix, pivot}]}  — pivot = the object's footprint centre at floor level

import * as THREE from "three";
import { TransformControls } from "three/addons/controls/TransformControls.js";

const DEG = Math.PI / 180;

/**
 * Generated GLBs bake every object's vertices in world coordinates (node transform = identity), so turning or scaling
 * a node would swing it around the world origin. Re-pivot each top-level node on its own footprint centre at floor
 * level: geometry shifted by -p, node moved by +p — same picture, sensible gizmo. The pivot is stored with saved edits
 * so they stay right even if a later load computes a slightly different pivot.
 */
export function repivot(root) {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3(), c = new THREE.Vector3(), inv = new THREE.Matrix4(), T = new THREE.Matrix4();
  for (const n of root.children) {
    box.setFromObject(n);
    if (box.isEmpty()) continue;
    box.getCenter(c);
    const pw = new THREE.Vector3(c.x, box.min.y, c.z).set(...[c.x, box.min.y, c.z].map((v) => Math.round(v * 1e4) / 1e4));
    const pl = pw.clone().applyMatrix4(inv.copy(n.matrixWorld).invert());     // pivot in the node's own frame
    if (n.isMesh) n.geometry.translate(-pl.x, -pl.y, -pl.z);
    else for (const ch of n.children) ch.position.sub(pl);
    n.updateMatrix();
    n.matrix.multiply(T.makeTranslation(pl.x, pl.y, pl.z));
    n.matrix.decompose(n.position, n.quaternion, n.scale);
    n.userData.pivot = pw.toArray();
  }
  root.updateMatrixWorld(true);
}

// a matrix saved against an older pivot, expressed for the current one: M' = M · T(p_now − p_saved)
function rebase(m, saved, now) {
  if (!Array.isArray(saved) || !Array.isArray(now)) return m;
  const d = [now[0] - saved[0], now[1] - saved[1], now[2] - saved[2]];
  if (Math.hypot(...d) < 1e-5) return m;
  return m.multiply(new THREE.Matrix4().makeTranslation(d[0], d[1], d[2]));
}

/** Remember every top-level node's original local + world matrix (before edits / physics touch them). */
export function captureOriginals(root) {
  root.updateMatrixWorld(true);
  for (const n of root.children) {
    n.userData.origLocal = n.matrix.clone();
    n.userData.origWorld = n.matrixWorld.clone();
  }
}

/** Apply a saved edits file to a freshly loaded scene. Returns the number of changes applied. */
export function applyEdits(root, edits) {
  if (!edits || typeof edits !== "object") return 0;
  let n = 0;
  const m = new THREE.Matrix4();
  for (const [name, e] of Object.entries(edits.nodes || {})) {
    const node = root.getObjectByName(name);
    if (!node) continue;
    if (Array.isArray(e.matrix) && e.matrix.length === 16) {
      rebase(m.fromArray(e.matrix), e.pivot, node.userData.pivot).decompose(node.position, node.quaternion, node.scale);
    }
    node.visible = !e.hidden;
    node.userData.edited = true;
    n++;
  }
  for (const a of edits.added || []) {
    const src = root.getObjectByName(a.source);
    if (!src || root.getObjectByName(a.name)) continue;
    const c = cloneNode(src, a.name);
    rebase(m.fromArray(a.matrix), a.pivot, src.userData.pivot).decompose(c.position, c.quaternion, c.scale);
    src.parent.add(c);
    n++;
  }
  root.updateMatrixWorld(true);
  return n;
}

function cloneNode(src, name) {
  const c = src.clone(true);
  c.name = name;
  c.userData = { ...src.userData, source: src.userData.source || src.name, added: true };
  c.traverse((o) => { if (o.isMesh) { o.castShadow = o.castShadow; o.receiveShadow = o.receiveShadow; } });
  return c;
}

const sameMatrix = (a, b) => a.elements.every((v, i) => Math.abs(v - b.elements[i]) < 1e-6);

export class SceneEditor {
  /**
   * @param {object} o  {scene, camera, renderer, root, orbit, sceneId, api, toast, onChange(dirty), onSelect(node)}
   */
  constructor(o) {
    Object.assign(this, o);
    this.active = false;
    this.selected = null;
    this.allowRoom = false;
    this.snap = false;
    this.dirty = false;
    this.undoStack = [];
    this.redoStack = [];
    this.copyCount = 0;
    this.box = new THREE.BoxHelper(undefined, 0xffc93c);
    this.box.visible = false;
    this.box.material.depthTest = false;
    this.box.renderOrder = 20;
    this.scene.add(this.box);

    this.tc = new TransformControls(this.camera, this.renderer.domElement);
    this.tc.setSize(0.9);
    this.helper = this.tc.getHelper();
    this.helper.visible = false;
    this.scene.add(this.helper);
    this.tc.addEventListener("dragging-changed", (e) => { if (this.orbit) this.orbit.enabled = !e.value; });
    this.tc.addEventListener("mouseDown", () => { this._before = this.#snapshot(this.selected); this._scale0 = this.selected?.scale.clone(); });
    this.tc.addEventListener("objectChange", () => {
      const n = this.selected;
      if (!n) return;
      if (this.tc.mode === "scale" && !this.shift && this._scale0) {
        // uniform by default: take whichever axis the user dragged
        const d = [n.scale.x / this._scale0.x, n.scale.y / this._scale0.y, n.scale.z / this._scale0.z];
        const k = d.reduce((a, b) => (Math.abs(b - 1) > Math.abs(a - 1) ? b : a), 1);
        n.scale.copy(this._scale0).multiplyScalar(k);
      }
      this.box.update();
      this.onInspector?.(n);
    });
    this.tc.addEventListener("mouseUp", () => {
      if (!this.selected || !this._before) return;
      const after = this.#snapshot(this.selected);
      if (!sameMatrix(this._before.matrix, after.matrix)) this.#push({ type: "xf", name: this.selected.name, before: this._before, after });
      this._before = null;
    });
    this.#setMode("translate");

    // click to select (a short click, not the end of an orbit drag)
    const dom = this.renderer.domElement;
    let down = null;
    dom.addEventListener("pointerdown", (e) => { if (this.active) down = { x: e.clientX, y: e.clientY }; });
    dom.addEventListener("pointerup", (e) => {
      if (!this.active || !down) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5;
      down = null;
      if (moved || this.tc.dragging || this.tc.axis) return;
      this.select(this.pick(e.clientX, e.clientY));
    });
    window.addEventListener("keydown", (e) => this.#key(e));
    window.addEventListener("keyup", (e) => { if (e.key === "Shift") this.shift = false; });
    window.addEventListener("beforeunload", (e) => { if (this.dirty) { e.preventDefault(); e.returnValue = ""; } });
  }

  // ── public ─────────────────────────────────────────────────────────────────
  setActive(on) {
    this.active = on;
    if (!on) this.select(null);
    this.helper.visible = on && !!this.selected;
  }

  selectable(node) {
    if (!node || node === this.root) return false;
    if (node.name.startsWith("room_")) return this.allowRoom;
    return true;
  }

  /** The top-level node under the cursor (meshes are often nested one level under their node). */
  pick(clientX, clientY) {
    const r = this.renderer.domElement.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1), this.camera);
    const hits = ray.intersectObject(this.root, true);
    for (const h of hits) {
      let o = h.object;
      if (!isShown(o)) continue;
      while (o.parent && o.parent !== this.root) o = o.parent;
      if (this.selectable(o)) return o;
    }
    return null;
  }

  select(node) {
    this.selected = node && this.selectable(node) ? node : null;
    if (this.selected) {
      this.tc.attach(this.selected);
      this.box.setFromObject(this.selected);
      this.box.visible = true;
    } else {
      this.tc.detach();
      this.box.visible = false;
    }
    this.helper.visible = this.active && !!this.selected;
    this.onSelect?.(this.selected);
    this.onInspector?.(this.selected);
  }

  /** Highlight without a gizmo (outside edit mode, e.g. clicking an object in the list). */
  highlight(node) {
    if (!node) { this.box.visible = false; return; }
    this.box.setFromObject(node);
    this.box.visible = true;
  }

  setMode(m) { this.#setMode(m); }
  setSnap(on) {
    this.snap = on;
    this.tc.setTranslationSnap(on ? 0.05 : null);
    this.tc.setRotationSnap(on ? 15 * DEG : null);
    this.tc.setScaleSnap(on ? 0.05 : null);
  }

  hide() {
    const n = this.selected;
    if (!n) return;
    const before = this.#snapshot(n);
    if (n.userData.added) {        // a copy made here: deleting removes it entirely
      this.#push({ type: "remove", name: n.name, node: n, parent: n.parent, before });
      n.parent.remove(n);
    } else {
      n.visible = false;
      this.#push({ type: "xf", name: n.name, before, after: this.#snapshot(n) });
    }
    this.select(null);
  }

  duplicate() {
    const n = this.selected;
    if (!n) return;
    const source = n.userData.source || n.name;
    let name;
    do { name = `${source}__copy${++this.copyCount}`; } while (this.root.getObjectByName(name));
    const c = cloneNode(n, name);
    c.userData.source = source;
    // a step to the side, along the camera's right, so the copy is visible
    const right = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0).setY(0).normalize();
    const size = new THREE.Box3().setFromObject(n).getSize(new THREE.Vector3());
    c.position.addScaledVector(right, Math.max(0.25, Math.max(size.x, size.z) * 1.1));
    n.parent.add(c);
    this.#push({ type: "add", name, node: c, parent: n.parent });
    this.select(c);
  }

  reset() {
    const n = this.selected;
    if (!n) return;
    if (n.userData.added) return this.hide();
    const before = this.#snapshot(n);
    n.userData.origLocal.decompose(n.position, n.quaternion, n.scale);
    n.visible = true;
    n.updateMatrix();
    this.#push({ type: "xf", name: n.name, before, after: this.#snapshot(n) });
    this.box.setFromObject(n);
    this.onInspector?.(n);
  }

  /** Numeric edits from the inspector: {x, y, z, yawDeg, scale}. */
  setNumeric(v) {
    const n = this.selected;
    if (!n) return;
    const before = this.#snapshot(n);
    if (v.x != null) n.position.x = v.x;
    if (v.y != null) n.position.y = v.y;
    if (v.z != null) n.position.z = v.z;
    if (v.yawDeg != null) {
      const e = new THREE.Euler().setFromQuaternion(n.quaternion, "YXZ");
      e.y = v.yawDeg * DEG;
      n.quaternion.setFromEuler(e);
    }
    if (v.scale != null && v.scale > 0) {
      const cur = (n.scale.x + n.scale.y + n.scale.z) / 3;
      n.scale.multiplyScalar(v.scale / cur);
    }
    n.updateMatrix();
    this.#push({ type: "xf", name: n.name, before, after: this.#snapshot(n) });
    this.box.setFromObject(n);
  }

  undo() { const a = this.undoStack.pop(); if (a) { this.#revert(a); this.redoStack.push(a); this.#changed(); } }
  redo() { const a = this.redoStack.pop(); if (a) { this.#replay(a); this.undoStack.push(a); this.#changed(); } }

  /** The edits file for everything that differs from the original scene. */
  collect() {
    const out = { version: 1, nodes: {}, added: [] };
    for (const n of this.root.children) {
      n.updateMatrix();
      if (n.userData.added) {
        out.added.push({ source: n.userData.source, name: n.name, matrix: n.matrix.toArray(), pivot: n.userData.pivot });
        continue;
      }
      if (!n.userData.origLocal || !n.userData.edited) continue;
      const moved = !sameMatrix(n.matrix, n.userData.origLocal);
      if (moved || !n.visible) out.nodes[n.name] = { matrix: n.matrix.toArray(), hidden: !n.visible, pivot: n.userData.pivot };
    }
    return out;
  }

  async save() {
    const edits = this.collect();
    await this.api.saveEdits(this.sceneId, edits);
    this.dirty = false;
    this.onChange?.(false);
    return edits;
  }

  // ── internals ──────────────────────────────────────────────────────────────
  #setMode(m) {
    this.tc.setMode(m);
    const rot = m === "rotate";
    this.tc.showX = !rot;            // turn around the vertical axis only
    this.tc.showZ = !rot;
    this.tc.showY = true;
    this.mode = m;
    this.onMode?.(m);
  }

  #snapshot(n) {
    n.updateMatrix();
    return { matrix: n.matrix.clone(), visible: n.visible };
  }

  #restore(name, snap) {
    const n = this.root.getObjectByName(name);
    if (!n) return;
    snap.matrix.decompose(n.position, n.quaternion, n.scale);
    n.visible = snap.visible;
    n.updateMatrix();
    if (n === this.selected) { this.box.setFromObject(n); this.onInspector?.(n); }
  }

  #push(a) {
    const n = this.root.getObjectByName(a.name);
    if (n) n.userData.edited = true;      // only what the user touched is saved (physics nudges are not edits)
    this.undoStack.push(a);
    if (this.undoStack.length > 200) this.undoStack.shift();
    this.redoStack.length = 0;
    this.#changed();
  }

  #revert(a) {
    if (a.type === "xf") this.#restore(a.name, a.before);
    else if (a.type === "add") { if (this.selected === a.node) this.select(null); a.parent.remove(a.node); }
    else if (a.type === "remove") { a.parent.add(a.node); }
  }

  #replay(a) {
    if (a.type === "xf") this.#restore(a.name, a.after);
    else if (a.type === "add") a.parent.add(a.node);
    else if (a.type === "remove") { if (this.selected === a.node) this.select(null); a.parent.remove(a.node); }
  }

  #changed() {
    this.dirty = true;
    this.onChange?.(true);
  }

  #key(e) {
    if (e.key === "Shift") this.shift = true;
    if (!this.active || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target?.tagName)) return;
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.code === "KeyZ") { e.preventDefault(); e.shiftKey ? this.redo() : this.undo(); return; }
    if (mod && e.code === "KeyY") { e.preventDefault(); this.redo(); return; }
    if (mod && e.code === "KeyD") { e.preventDefault(); this.duplicate(); return; }
    if (mod) return;
    if (e.code === "KeyW") this.#setMode("translate");
    else if (e.code === "KeyE") this.#setMode("rotate");
    else if (e.code === "KeyR") this.#setMode("scale");
    else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); this.hide(); }
  }
}

function isShown(o) {
  for (let p = o; p; p = p.parent) if (!p.visible) return false;
  return true;
}
