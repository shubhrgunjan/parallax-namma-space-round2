// guide.js — active navigation: route on the floor, destination beacon,
// turn-by-turn steps, live instruction, re-routing and auto-walk.

import * as THREE from "three";
import { progressAlong } from "./navgrid.js";

const ROUTE_COLOR = new THREE.Color("#1a73e8");
const WALK_MPS = 1.2;       // for ETA
const REROUTE_DIST = 1.0;   // metres off-route before recomputing
const ARRIVE_DIST = 0.9;
const TURN_MIN_DEG = 28;

const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const seglen = (a, b) => Math.hypot(b.x - a.x, b.z - a.z);

export function formatDistance(m) {
  return m < 10 ? `${m.toFixed(1)} m` : `${Math.round(m)} m`;
}
export function formatEta(m) {
  const s = Math.max(1, Math.round(m / WALK_MPS));
  return s < 60 ? `${s} s` : `${Math.round(s / 60)} min`;
}

/** Turn-by-turn steps for a polyline: [{type, text, dist, vertex}] */
export function routeSteps(points, destName) {
  const steps = [];
  let acc = 0, startVertex = 0, pending = { type: "start", text: "Start walking" };
  for (let i = 1; i < points.length; i++) {
    acc += seglen(points[i - 1], points[i]);
    if (i === points.length - 1) break;
    const a = points[i - 1], b = points[i], c = points[i + 1];
    const ang = (wrapAngle(Math.atan2(c.x - b.x, c.z - b.z) - Math.atan2(b.x - a.x, b.z - a.z)) * 180) / Math.PI;
    if (Math.abs(ang) < TURN_MIN_DEG) continue;
    steps.push({ ...pending, dist: acc, vertex: startVertex });
    const cross = (b.x - a.x) * (c.z - b.z) - (b.z - a.z) * (c.x - b.x); // >0 = right when facing -Z
    const dir = cross > 0 ? "right" : "left";
    pending = Math.abs(ang) > 60 ? { type: dir, text: `Turn ${dir}` } : { type: `slight-${dir}`, text: `Bear ${dir}` };
    acc = 0;
    startVertex = i;
  }
  steps.push({ ...pending, dist: acc, vertex: startVertex });
  steps.push({ type: "arrive", text: `Arrive at ${destName}`, dist: 0, vertex: points.length - 1 });
  return steps;
}

function chevronGeometry() {
  const s = new THREE.Shape();
  s.moveTo(0, 0.16); s.lineTo(0.16, -0.04); s.lineTo(0.09, -0.04); s.lineTo(0, 0.06);
  s.lineTo(-0.09, -0.04); s.lineTo(-0.16, -0.04); s.closePath();
  const g = new THREE.ShapeGeometry(s);
  g.rotateX(-Math.PI / 2); // lie on the floor, pointing toward -Z
  return g;
}

export class Guide {
  /**
   * ui callbacks:
   *   onStart(dest, route, steps), onReroute(route, steps), onStop(reason: "arrived"|"cancelled"),
   *   onTick({ text, sub, relAngle, stepIndex, remaining }), toast(msg)
   */
  constructor(scene, grid, controls, ui) {
    this.scene = scene;
    this.grid = grid;
    this.controls = controls;
    this.ui = ui;
    this.dest = null;
    this.route = null;
    this.steps = [];
    this.flow = 0;
    this.lastReroute = 0;

    this.group = new THREE.Group();
    scene.add(this.group);
    this.chevrons = new THREE.InstancedMesh(chevronGeometry(),
      new THREE.MeshBasicMaterial({ color: "#ffffff", transparent: true, opacity: 0.95, depthTest: false }), 600);
    this.chevrons.count = 0;
    this.chevrons.frustumCulled = false;
    this.chevrons.renderOrder = 5;
    this.group.add(this.chevrons);
    this.ribbon = null;

    const beamMat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, depthTest: false, side: THREE.DoubleSide,
      uniforms: { color: { value: ROUTE_COLOR }, time: { value: 0 } },
      vertexShader: "varying float vY; void main(){ vY = position.y; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0);}",
      fragmentShader: "uniform vec3 color; uniform float time; varying float vY; void main(){ float a = (1.0 - vY/3.0) * (0.45 + 0.15*sin(time*3.0 - vY*4.0)); gl_FragColor = vec4(color, a); }",
    });
    const beamGeo = new THREE.CylinderGeometry(0.2, 0.2, 3, 24, 1, true);
    beamGeo.translate(0, 1.5, 0);
    this.beam = new THREE.Mesh(beamGeo, beamMat);
    this.ring = new THREE.Mesh(new THREE.RingGeometry(0.28, 0.38, 40),
      new THREE.MeshBasicMaterial({ color: ROUTE_COLOR, transparent: true, depthTest: false, side: THREE.DoubleSide }));
    this.ring.rotation.x = -Math.PI / 2;
    this.ring.position.y = 0.03;
    this.beacon = new THREE.Group();
    this.beacon.add(this.beam, this.ring);
    this.beacon.visible = false;
    this.beacon.renderOrder = 4;
    scene.add(this.beacon);
  }

  get active() { return !!this.dest; }

  /** Start navigating to {name, x, z}. Returns false when unreachable. */
  start(dest) {
    this.dest = dest;
    if (!this.#reroute()) {
      this.ui.toast(`No walkable route to ${dest.name} from here`);
      this.dest = null;
      return false;
    }
    this.beacon.position.set(this.route.goal.x, 0, this.route.goal.z);
    this.beacon.visible = true;
    this.ui.onStart(dest, this.route, this.steps);
    return true;
  }

  stop(reason = "cancelled") {
    this.controls.stopFollow();
    const had = !!this.dest;
    this.dest = null;
    this.route = null;
    this.chevrons.count = 0;
    if (this.ribbon) { this.group.remove(this.ribbon); this.ribbon.geometry.dispose(); this.ribbon = null; }
    this.beacon.visible = false;
    if (had) this.ui.onStop(reason);
  }

  async autoWalk() {
    if (!this.route) return false;
    if (this.controls.follow) { this.controls.stopFollow(); return false; }
    if (this.controls.mode !== "walk") this.controls.toggleMode();
    if (!this.#reroute()) return false;
    this.ui.onReroute?.(this.route, this.steps);
    const p = this.controls.followPath(this.route.points);
    this.ui.onAutoWalk?.(true);
    await p;
    this.ui.onAutoWalk?.(false);
    return true;
  }

  #reroute() {
    const p = this.controls.position;
    const route = this.grid.findPath({ x: p.x, z: p.z }, { x: this.dest.x, z: this.dest.z });
    if (!route) return false;
    this.route = route;
    this.beacon.position.set(route.goal.x, 0, route.goal.z);
    this.steps = routeSteps(route.points, this.dest.name);
    this.#buildRibbon(route.points);
    this.lastReroute = performance.now();
    return true;
  }

  #buildRibbon(points) {
    if (this.ribbon) { this.group.remove(this.ribbon); this.ribbon.geometry.dispose(); }
    const pos = [];
    const w = 0.22, y = 0.02;
    for (let i = 0; i < points.length - 1; i++) {
      const a = points[i], b = points[i + 1];
      const L = seglen(a, b) || 1;
      const nx = (-(b.z - a.z) / L) * w, nz = ((b.x - a.x) / L) * w;
      pos.push(a.x + nx, y, a.z + nz, a.x - nx, y, a.z - nz, b.x + nx, y, b.z + nz,
               b.x + nx, y, b.z + nz, a.x - nx, y, a.z - nz, b.x - nx, y, b.z - nz);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    this.ribbon = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: ROUTE_COLOR, transparent: true, opacity: 0.8, depthTest: false, side: THREE.DoubleSide }));
    this.ribbon.renderOrder = 4;
    this.group.add(this.ribbon);
  }

  // White chevrons every 0.7 m on the blue ribbon, flowing toward the destination.
  #layoutChevrons(points, startSeg, startT) {
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), one = new THREE.Vector3(1, 1, 1);
    const spacing = 0.7, max = this.chevrons.instanceMatrix.count;
    let n = 0;
    let carry = spacing - (this.flow % spacing);
    for (let i = startSeg; i < points.length - 1 && n < max; i++) {
      const a = points[i], b = points[i + 1];
      const dx = b.x - a.x, dz = b.z - a.z, L = Math.hypot(dx, dz);
      if (L < 1e-6) continue;
      q.setFromAxisAngle(up, Math.atan2(-dx, -dz));
      let s = i === startSeg ? startT * L + carry : carry;
      for (; s < L && n < max; s += spacing) {
        m.compose(new THREE.Vector3(a.x + (dx / L) * s, 0.03, a.z + (dz / L) * s), q, one);
        this.chevrons.setMatrixAt(n++, m);
      }
      carry = s - L;
    }
    this.chevrons.count = n;
    this.chevrons.instanceMatrix.needsUpdate = true;
  }

  update(dt, time) {
    this.beam.material.uniforms.time.value = time;
    const pulse = 1 + 0.25 * Math.sin(time * 4);
    this.ring.scale.set(pulse, pulse, pulse);
    if (!this.route) return;

    const p = this.controls.position;
    let prog = progressAlong(this.route.points, p);
    if (prog.dist > REROUTE_DIST && !this.controls.follow && performance.now() - this.lastReroute > 400) {
      if (this.#reroute()) {
        prog = progressAlong(this.route.points, p);
        this.ui.onReroute?.(this.route, this.steps);
      }
    }
    this.flow += dt * 0.9;
    this.#layoutChevrons(this.route.points, prog.seg, prog.t);

    const remaining = prog.remaining + Math.min(prog.dist, 1.5);
    if (remaining < ARRIVE_DIST) {
      const name = this.dest.name;
      this.stop("arrived");
      this.ui.toast(`You have arrived at ${name}`);
      return;
    }

    // Direction to a point ~1.2 m ahead, relative to where the visitor looks (+ = left)
    const ahead = this.#pointAhead(prog, 1.2);
    const rel = wrapAngle(Math.atan2(-(ahead.x - p.x), -(ahead.z - p.z)) - this.controls.yaw);
    const relDeg = (rel * 180) / Math.PI;

    let stepIndex = 0;
    for (let i = 0; i < this.steps.length; i++) if (this.steps[i].vertex <= prog.seg) stepIndex = i;
    const next = this.steps[stepIndex + 1];
    const toNext = next ? this.#distanceToVertex(prog, next.vertex) : remaining;
    const distanceLabel = this.ui.distanceLabel ?? formatDistance;

    let text;
    if (Math.abs(relDeg) > 135) text = "Turn around";
    else if (Math.abs(relDeg) > 55) text = relDeg > 0 ? "Turn left" : "Turn right";
    else if (next && next.type !== "arrive" && toNext < 1.2) text = `${next.text} now`;
    else if (next && next.type !== "arrive") text = `In ${distanceLabel(toNext)}, ${next.text.toLowerCase()}`;
    else text = `${this.dest.name} is ${distanceLabel(remaining)} ahead`;

    const sub = distanceLabel(remaining) + (this.ui.showEta === false ? "" : ` · ${formatEta(remaining)}`);
    this.ui.onTick({ text, sub, relAngle: rel, stepIndex, remaining });
  }

  #distanceToVertex(prog, vertex) {
    const pts = this.route.points;
    if (vertex <= prog.seg) return 0;
    let d = seglen(prog, pts[prog.seg + 1]);
    for (let i = prog.seg + 1; i < vertex; i++) d += seglen(pts[i], pts[i + 1]);
    return d;
  }

  #pointAhead(prog, dist) {
    const pts = this.route.points;
    let px = prog.x, pz = prog.z;
    for (let i = prog.seg + 1; i < pts.length; i++) {
      const d = Math.hypot(pts[i].x - px, pts[i].z - pz);
      if (d >= dist) return { x: px + ((pts[i].x - px) * dist) / d, z: pz + ((pts[i].z - pz) * dist) / d };
      dist -= d; px = pts[i].x; pz = pts[i].z;
    }
    return pts[pts.length - 1];
  }
}
