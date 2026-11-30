// controls.js — first-person walk / fly controls with floor-grid collision.
//
// Desktop: WASD/arrows + drag-to-look, optional pointer-lock mouse-look (L).
// Touch:   drag on the left half = virtual joystick, right half = look.
// A short click/tap (no drag) is reported through onPick(ndcX, ndcY).

import * as THREE from "three";

const WALK_SPEED = 1.6;   // m/s, brisk indoor walk
const RUN_SPEED = 3.4;
const LOOK_SPEED = 0.0032; // rad per pixel
const DRAG_THRESHOLD = 5;  // px before a press counts as a drag

const easeInOut = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));

export class WalkControls {
  constructor(camera, dom, grid, { eyeHeight = 1.6, onPick = () => {}, onUserMove = () => {} } = {}) {
    this.camera = camera;
    this.dom = dom;
    this.grid = grid;
    this.eyeHeight = eyeHeight;
    this.onPick = onPick;
    this.onUserMove = onUserMove;

    this.position = new THREE.Vector3(0, eyeHeight, 0);
    this.yaw = 0;
    this.pitch = 0;
    this.mode = "walk";
    this.enabled = true;
    this.keys = new Set();
    this.joy = { x: 0, y: 0 };
    this.anim = null;   // camera transition in progress
    this.follow = null; // auto-walk along a path
    this.bob = 0;

    camera.rotation.order = "YXZ";
    this.#bind();
  }

  // ── public API ─────────────────────────────────────────────────────────────
  setPose(x, y, z, yaw = this.yaw, pitch = 0) {
    this.position.set(x, y, z);
    this.yaw = yaw;
    this.pitch = pitch;
    this.#apply();
  }

  toggleMode() {
    this.mode = this.mode === "walk" ? "fly" : "walk";
    if (this.mode === "walk") {
      this.anim = this.#makeAnim({ x: this.position.x, y: this.eyeHeight, z: this.position.z }, this.yaw, Math.min(this.pitch, 0.2), 0.5);
    }
    return this.mode;
  }

  // Smooth camera transition (used for "jump to" and search results).
  flyTo(target, yaw, pitch = -0.1, duration = 1.2) {
    this.follow = null;
    this.anim = this.#makeAnim(target, yaw, pitch, duration);
    return new Promise((resolve) => (this.anim.resolve = resolve));
  }

  // Auto-walk along [{x,z}...]; returns when finished or cancelled.
  followPath(points, speed = 1.4) {
    this.anim = null;
    this.follow = { points, speed, seg: 0, done: null };
    return new Promise((resolve) => (this.follow.done = resolve));
  }

  stopFollow() {
    if (this.follow) { this.follow.done?.(false); this.follow = null; }
  }

  get pointerLocked() { return document.pointerLockElement === this.dom; }

  // ── per-frame update ───────────────────────────────────────────────────────
  update(dt) {
    if (!this.enabled) return;   // another camera controller (orbit / edit) owns the camera
    dt = Math.min(dt, 0.1);
    if (this.anim) return this.#stepAnim(dt);

    const k = this.keys;
    let fwd = (k.has("KeyW") || k.has("ArrowUp") ? 1 : 0) - (k.has("KeyS") || k.has("ArrowDown") ? 1 : 0);
    let side = (k.has("KeyD") || k.has("ArrowRight") ? 1 : 0) - (k.has("KeyA") || k.has("ArrowLeft") ? 1 : 0);
    fwd += -this.joy.y;
    side += this.joy.x;
    let up = 0;
    if (this.mode === "fly") up = (k.has("Space") ? 1 : 0) - (k.has("KeyC") ? 1 : 0);

    const userMoving = fwd || side || up;
    if (userMoving && this.follow) this.stopFollow();
    if (this.follow) return this.#stepFollow(dt);

    if (userMoving) {
      this.onUserMove();
      const speed = (k.has("ShiftLeft") || k.has("ShiftRight") ? RUN_SPEED : WALK_SPEED) * dt;
      const len = Math.hypot(fwd, side) || 1;
      const sx = Math.sin(this.yaw), cz = Math.cos(this.yaw);
      // camera looks along -Z when yaw = 0
      const dx = (-sx * fwd + cz * side) / Math.max(len, 1) * speed;
      const dz = (-cz * fwd - sx * side) / Math.max(len, 1) * speed;
      if (this.mode === "walk" && this.grid) {
        const p = this.grid.slide(this.position, dx, dz);
        this.position.x = p.x;
        this.position.z = p.z;
        this.bob += dt * 9;
      } else {
        // fly mode moves along the full view direction
        const cp = Math.cos(this.pitch), spch = Math.sin(this.pitch);
        this.position.x += dx * (this.mode === "fly" ? cp : 1);
        this.position.z += dz * (this.mode === "fly" ? cp : 1);
        this.position.y += (fwd / Math.max(len, 1)) * spch * speed + up * speed;
      }
    }
    this.#apply();
  }

  // ── internals ──────────────────────────────────────────────────────────────
  #apply() {
    const bobY = this.mode === "walk" ? Math.sin(this.bob) * 0.012 : 0;
    this.camera.position.set(this.position.x, this.position.y + bobY, this.position.z);
    this.camera.rotation.set(this.pitch, this.yaw, 0);
  }

  #makeAnim(target, yaw, pitch, duration) {
    return {
      t: 0, duration,
      from: this.position.clone(), to: new THREE.Vector3(target.x, target.y ?? this.position.y, target.z),
      yaw0: this.yaw, yaw1: this.yaw + wrapAngle(yaw - this.yaw),
      pitch0: this.pitch, pitch1: pitch, resolve: null,
    };
  }

  #stepAnim(dt) {
    const a = this.anim;
    a.t = Math.min(1, a.t + dt / a.duration);
    const e = easeInOut(a.t);
    this.position.lerpVectors(a.from, a.to, e);
    // a little arc so jumps read as motion through the space
    this.position.y += Math.sin(Math.PI * e) * Math.min(1.5, a.from.distanceTo(a.to) * 0.08);
    this.yaw = a.yaw0 + (a.yaw1 - a.yaw0) * e;
    this.pitch = a.pitch0 + (a.pitch1 - a.pitch0) * e;
    this.#apply();
    if (a.t >= 1) { this.anim = null; a.resolve?.(); }
  }

  #stepFollow(dt) {
    const f = this.follow;
    const pts = f.points;
    let budget = f.speed * dt;
    while (budget > 0 && f.seg < pts.length - 1) {
      const b = pts[f.seg + 1];
      const dx = b.x - this.position.x, dz = b.z - this.position.z;
      const d = Math.hypot(dx, dz);
      if (d <= budget) { this.position.x = b.x; this.position.z = b.z; budget -= d; f.seg++; }
      else { this.position.x += (dx / d) * budget; this.position.z += (dz / d) * budget; budget = 0; }
    }
    // look ~1.5 m ahead along the path, turning smoothly like a game camera
    const look = this.#lookAhead(pts, f.seg, 1.5);
    if (look) {
      const target = Math.atan2(-(look.x - this.position.x), -(look.z - this.position.z));
      this.yaw += wrapAngle(target - this.yaw) * Math.min(1, dt * 4);
      this.pitch += (-0.08 - this.pitch) * Math.min(1, dt * 3);
    }
    this.position.y += (this.eyeHeight - this.position.y) * Math.min(1, dt * 4);
    this.bob += dt * 9;
    this.#apply();
    if (f.seg >= pts.length - 1) { this.follow = null; f.done?.(true); }
  }

  #lookAhead(pts, seg, dist) {
    let px = this.position.x, pz = this.position.z;
    for (let i = seg + 1; i < pts.length; i++) {
      const d = Math.hypot(pts[i].x - px, pts[i].z - pz);
      if (d >= dist) return { x: px + (pts[i].x - px) * (dist / d), z: pz + (pts[i].z - pz) * (dist / d) };
      dist -= d; px = pts[i].x; pz = pts[i].z;
    }
    return pts.length ? pts[pts.length - 1] : null;
  }

  #look(dx, dy) {
    this.yaw -= dx * LOOK_SPEED;
    this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch - dy * LOOK_SPEED));
    if (this.follow) this.stopFollow();
    this.#apply();
  }

  #bind() {
    const typing = (e) => /^(INPUT|TEXTAREA|SELECT)$/.test(e.target?.tagName);
    window.addEventListener("keydown", (e) => {
      if (typing(e) || !this.enabled) return;
      this.keys.add(e.code);
      if (e.code === "KeyL") this.pointerLocked ? document.exitPointerLock() : this.dom.requestPointerLock?.();
      if (e.code === "Space" && this.mode === "fly") e.preventDefault();
    });
    window.addEventListener("keyup", (e) => this.keys.delete(e.code));
    window.addEventListener("blur", () => this.keys.clear());

    // Mouse / pen: drag to look, click to pick
    let press = null;
    this.dom.addEventListener("pointerdown", (e) => {
      if (e.pointerType === "touch" || !this.enabled) return;
      press = { x: e.clientX, y: e.clientY, lx: e.clientX, ly: e.clientY, dragged: false };
      this.dom.setPointerCapture(e.pointerId);
    });
    this.dom.addEventListener("pointermove", (e) => {
      if (e.pointerType === "touch" || !this.enabled) return;
      if (this.pointerLocked) return this.#look(e.movementX, e.movementY);
      if (!press) return;
      if (!press.dragged && Math.hypot(e.clientX - press.x, e.clientY - press.y) > DRAG_THRESHOLD) press.dragged = true;
      if (press.dragged) this.#look(e.clientX - press.lx, e.clientY - press.ly);
      press.lx = e.clientX; press.ly = e.clientY;
    });
    this.dom.addEventListener("pointerup", (e) => {
      if (e.pointerType === "touch" || !this.enabled) { press = null; return; }
      if (this.pointerLocked) this.onPick(0, 0);
      else if (press && !press.dragged) this.#pickAt(e.clientX, e.clientY);
      press = null;
    });

    // Touch: left half joystick, right half look, tap to pick
    const joyEl = document.getElementById("joystick");
    const knob = joyEl?.querySelector(".knob");
    const touches = new Map();
    this.dom.addEventListener("touchstart", (e) => {
      if (!this.enabled) return;
      for (const t of e.changedTouches) {
        const isJoy = t.clientX < window.innerWidth * 0.45 && t.clientY > window.innerHeight * 0.35;
        touches.set(t.identifier, { kind: isJoy ? "joy" : "look", x0: t.clientX, y0: t.clientY, lx: t.clientX, ly: t.clientY, moved: false });
        if (isJoy && joyEl) { joyEl.hidden = false; joyEl.style.left = `${t.clientX}px`; joyEl.style.top = `${t.clientY}px`; }
      }
      e.preventDefault();
    }, { passive: false });
    this.dom.addEventListener("touchmove", (e) => {
      if (!this.enabled) return;
      for (const t of e.changedTouches) {
        const s = touches.get(t.identifier);
        if (!s) continue;
        if (Math.hypot(t.clientX - s.x0, t.clientY - s.y0) > DRAG_THRESHOLD * 2) s.moved = true;
        if (s.kind === "look") { this.#look((t.clientX - s.lx) * 1.4, (t.clientY - s.ly) * 1.4); }
        else {
          const dx = t.clientX - s.x0, dy = t.clientY - s.y0;
          const r = Math.min(1, Math.hypot(dx, dy) / 50);
          const a = Math.atan2(dy, dx);
          this.joy = { x: Math.cos(a) * r, y: Math.sin(a) * r };
          if (knob) knob.style.transform = `translate(${Math.cos(a) * r * 36}px, ${Math.sin(a) * r * 36}px)`;
        }
        s.lx = t.clientX; s.ly = t.clientY;
      }
      e.preventDefault();
    }, { passive: false });
    const end = (e) => {
      if (!this.enabled) { touches.clear(); return; }
      for (const t of e.changedTouches) {
        const s = touches.get(t.identifier);
        if (!s) continue;
        if (!s.moved) this.#pickAt(t.clientX, t.clientY);
        if (s.kind === "joy") { this.joy = { x: 0, y: 0 }; if (joyEl) joyEl.hidden = true; if (knob) knob.style.transform = ""; }
        touches.delete(t.identifier);
      }
    };
    this.dom.addEventListener("touchend", end);
    this.dom.addEventListener("touchcancel", end);

    document.addEventListener("pointerlockchange", () => {
      document.getElementById("crosshair").hidden = !this.pointerLocked;
    });
  }

  #pickAt(clientX, clientY) {
    const r = this.dom.getBoundingClientRect();
    this.onPick(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
  }
}
