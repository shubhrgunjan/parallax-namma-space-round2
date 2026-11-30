// navgrid.js — walkability grid, obstacle-aware A* and path smoothing.
// Pure JS (no three.js) so it runs in the browser, a worker or Node tests.

export const FREE = 1; // floor that is not an obstacle
export const WALK = 2; // free and at least agentRadius away from obstacles
export const TIGHT = 4; // free with a squeeze's clearance (0.2 m a side, a 0.4 m gap): the fallback when WALK has no way through

const SQRT2 = Math.SQRT2;

function decodeBase64(b64) {
  if (typeof atob === "function") {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  return new Uint8Array(Buffer.from(b64, "base64"));
}

class MinHeap {
  constructor() { this.items = []; this.prio = []; }
  get size() { return this.items.length; }
  push(item, p) {
    const a = this.items, q = this.prio;
    let i = a.length;
    a.push(item); q.push(p);
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (q[parent] <= p) break;
      a[i] = a[parent]; q[i] = q[parent];
      i = parent;
    }
    a[i] = item; q[i] = p;
  }
  pop() {
    const a = this.items, q = this.prio;
    const top = a[0];
    const lastItem = a.pop(), lastP = q.pop();
    if (a.length) {
      let i = 0;
      const n = a.length;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i, mp = lastP;
        if (l < n && q[l] < mp) { m = l; mp = q[l]; }
        if (r < n && q[r] < mp) { m = r; mp = q[r]; }
        if (m === i) break;
        a[i] = a[m]; q[i] = q[m];
        i = m;
      }
      a[i] = lastItem; q[i] = lastP;
    }
    return top;
  }
}

export class NavGrid {
  constructor(nav) {
    this.cell = nav.cellSize;
    this.cols = nav.cols;
    this.rows = nav.rows;
    this.ox = nav.originX;
    this.oz = nav.originZ;
    this.agentRadius = nav.agentRadius ?? 0.25;
    this.data = nav.data instanceof Uint8Array ? nav.data : decodeBase64(nav.data);
    this.clearance = this.#computeClearance();
    this.#markTight(0.2);
  }

  // ── coordinates ────────────────────────────────────────────────────────────
  index(cx, cz) { return cz * this.cols + cx; }
  inBounds(cx, cz) { return cx >= 0 && cz >= 0 && cx < this.cols && cz < this.rows; }
  toCell(x, z) { return [Math.floor((x - this.ox) / this.cell), Math.floor((z - this.oz) / this.cell)]; }
  toWorld(cx, cz) { return { x: this.ox + (cx + 0.5) * this.cell, z: this.oz + (cz + 0.5) * this.cell }; }

  flagsAt(x, z) {
    const [cx, cz] = this.toCell(x, z);
    return this.inBounds(cx, cz) ? this.data[this.index(cx, cz)] : 0;
  }
  isFree(x, z) { return (this.flagsAt(x, z) & FREE) !== 0; }
  isWalkable(x, z) { return (this.flagsAt(x, z) & WALK) !== 0; }

  // TIGHT: free cells at least `side` metres from any non-free cell (Chebyshev BFS on the bare floor)
  #markTight(side) {
    const n = this.cols * this.rows, need = Math.max(1, Math.round(side / this.cell));
    const d = new Uint16Array(n).fill(65535), q = new Int32Array(n);
    let h = 0, t = 0;
    for (let i = 0; i < n; i++) if (!(this.data[i] & FREE)) { d[i] = 0; q[t++] = i; }
    while (h < t) {
      const i = q[h++], cx = i % this.cols, cz = (i / this.cols) | 0;
      for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) {
        const nx = cx + dx, nz = cz + dz;
        if ((dx || dz) && this.inBounds(nx, nz) && d[this.index(nx, nz)] > d[i] + 1) { d[this.index(nx, nz)] = d[i] + 1; q[t++] = this.index(nx, nz); }
      }
    }
    this.data = Uint8Array.from(this.data);       // own copy: the caller's grid stays as it was
    for (let i = 0; i < n; i++) if ((this.data[i] & FREE) && d[i] >= need) this.data[i] |= TIGHT;
  }

  // Distance (in cells) from each walkable cell to the nearest non-walkable cell.
  #computeClearance() {
    const n = this.cols * this.rows;
    const dist = new Uint16Array(n).fill(65535);
    const queue = new Int32Array(n);
    let head = 0, tail = 0;
    for (let i = 0; i < n; i++) if (!(this.data[i] & WALK)) { dist[i] = 0; queue[tail++] = i; }
    while (head < tail) {
      const i = queue[head++];
      const cx = i % this.cols, cz = (i / this.cols) | 0;
      const d = dist[i] + 1;
      if (cx > 0 && dist[i - 1] > d) { dist[i - 1] = d; queue[tail++] = i - 1; }
      if (cx < this.cols - 1 && dist[i + 1] > d) { dist[i + 1] = d; queue[tail++] = i + 1; }
      if (cz > 0 && dist[i - this.cols] > d) { dist[i - this.cols] = d; queue[tail++] = i - this.cols; }
      if (cz < this.rows - 1 && dist[i + this.cols] > d) { dist[i + this.cols] = d; queue[tail++] = i + this.cols; }
    }
    return dist;
  }

  // Nearest walkable cell centre to (x, z) by breadth-first search, or null.
  nearestWalkable(x, z, maxDist = 6, mask = WALK) {
    let [cx, cz] = this.toCell(x, z);
    cx = Math.min(Math.max(cx, 0), this.cols - 1);
    cz = Math.min(Math.max(cz, 0), this.rows - 1);
    if (this.data[this.index(cx, cz)] & mask) return this.toWorld(cx, cz);
    const maxR = Math.ceil(maxDist / this.cell);
    let best = null, bestD = Infinity;
    for (let r = 1; r <= maxR && !best; r++) {
      for (let dz = -r; dz <= r; dz++) {
        for (let dx = -r; dx <= r; dx++) {
          if (Math.max(Math.abs(dx), Math.abs(dz)) !== r) continue;
          const nx = cx + dx, nz = cz + dz;
          if (!this.inBounds(nx, nz) || !(this.data[this.index(nx, nz)] & mask)) continue;
          const d = dx * dx + dz * dz;
          if (d < bestD) { bestD = d; best = [nx, nz]; }
        }
      }
    }
    return best ? this.toWorld(best[0], best[1]) : null;
  }

  // True if a straight walk from a to b stays on walkable cells.
  lineOfSight(a, b, mask = WALK) {
    const dx = b.x - a.x, dz = b.z - a.z;
    const len = Math.hypot(dx, dz);
    const steps = Math.max(1, Math.ceil(len / (this.cell * 0.35)));
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      if (!(this.flagsAt(a.x + dx * t, a.z + dz * t) & mask)) return false;
    }
    return true;
  }

  /**
   * Obstacle-aware shortest walking path.
   * A* on the 8-connected grid (no corner cutting) with a soft penalty near walls so
   * routes keep to the middle of corridors, then line-of-sight smoothing.
   * When no path keeps a body's clearance (a sofa narrowing a corridor), it retries with a squeeze's clearance (a
   * 0.4 m gap, never through furniture): still a way through, flagged `tight`.
   * Returns { points: [{x,z}...], length, tight } or null when unreachable.
   */
  findPath(from, to, opts = {}) {
    return this.#route(from, to, WALK, opts) || this.#route(from, to, TIGHT, opts);
  }

  #route(from, to, mask, { wallPenalty = 2.0, comfortCells = 4 } = {}) {
    const s = this.nearestWalkable(from.x, from.z, 6, mask);
    const g = this.nearestWalkable(to.x, to.z, 6, mask);
    if (!s || !g) return null;
    const [sx, sz] = this.toCell(s.x, s.z);
    const [gx, gz] = this.toCell(g.x, g.z);
    const cols = this.cols, n = cols * this.rows;
    const start = this.index(sx, sz), goal = this.index(gx, gz);

    const gScore = new Float32Array(n).fill(Infinity);
    const came = new Int32Array(n).fill(-1);
    const closed = new Uint8Array(n);
    const open = new MinHeap();
    const h = (i) => {
      const dx = Math.abs((i % cols) - gx), dz = Math.abs(((i / cols) | 0) - gz);
      return (dx + dz) + (SQRT2 - 2) * Math.min(dx, dz); // octile distance
    };
    const penalty = (i) => {
      const c = this.clearance[i];
      return c >= comfortCells ? 0 : wallPenalty * (comfortCells - c) / comfortCells;
    };

    gScore[start] = 0;
    open.push(start, h(start));
    const N = [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1],
               [1, 1, SQRT2], [1, -1, SQRT2], [-1, 1, SQRT2], [-1, -1, SQRT2]];
    let found = false;
    while (open.size) {
      const cur = open.pop();
      if (cur === goal) { found = true; break; }
      if (closed[cur]) continue;
      closed[cur] = 1;
      const cx = cur % cols, cz = (cur / cols) | 0;
      for (const [dx, dz, cost] of N) {
        const nx = cx + dx, nz = cz + dz;
        if (!this.inBounds(nx, nz)) continue;
        const ni = this.index(nx, nz);
        if (closed[ni] || !(this.data[ni] & mask)) continue;
        if (dx && dz && (!(this.data[this.index(cx + dx, cz)] & mask) || !(this.data[this.index(cx, cz + dz)] & mask))) continue;
        const tentative = gScore[cur] + cost * (1 + penalty(ni));
        if (tentative < gScore[ni]) {
          gScore[ni] = tentative;
          came[ni] = cur;
          open.push(ni, tentative + h(ni));
        }
      }
    }
    if (!found) return null;

    const cells = [];
    for (let i = goal; i !== -1; i = came[i]) cells.push(i);
    cells.reverse();
    const raw = cells.map((i) => this.toWorld(i % cols, (i / cols) | 0));
    raw[0] = { x: from.x, z: from.z };
    if (!(this.flagsAt(from.x, from.z) & mask)) raw[0] = s;
    raw.push({ x: to.x, z: to.z });
    if (!(this.flagsAt(to.x, to.z) & mask)) raw.pop();
    const points = this.#smooth(raw, mask);
    let length = 0;
    for (let i = 1; i < points.length; i++) length += Math.hypot(points[i].x - points[i - 1].x, points[i].z - points[i - 1].z);
    return { points, length, goal: points[points.length - 1], tight: mask !== WALK };
  }

  // Greedy string pulling: from each anchor jump to the farthest visible point.
  #smooth(pts, mask = WALK) {
    if (pts.length <= 2) return pts;
    const out = [pts[0]];
    let i = 0;
    while (i < pts.length - 1) {
      let j = pts.length - 1;
      while (j > i + 1 && !this.lineOfSight(pts[i], pts[j], mask)) j--;
      out.push(pts[j]);
      i = j;
    }
    return out;
  }

  /**
   * Move a body of `radius` from pos by (dx, dz), sliding along walls.
   * Uses the FREE layer (true geometry), not the inflated WALK layer.
   */
  slide(pos, dx, dz, radius = 0.18) {
    const ok = (x, z) => {
      for (let k = 0; k < 8; k++) {
        const a = (k / 8) * Math.PI * 2;
        if (!this.isFree(x + Math.cos(a) * radius, z + Math.sin(a) * radius)) return false;
      }
      return this.isFree(x, z);
    };
    // If we are already somewhere invalid (e.g. spawned in clutter) let the user walk out.
    if (!ok(pos.x, pos.z)) return { x: pos.x + dx, z: pos.z + dz };
    if (ok(pos.x + dx, pos.z + dz)) return { x: pos.x + dx, z: pos.z + dz };
    if (ok(pos.x + dx, pos.z)) return { x: pos.x + dx, z: pos.z };
    if (ok(pos.x, pos.z + dz)) return { x: pos.x, z: pos.z + dz };
    return { x: pos.x, z: pos.z };
  }
}

// Utility: distance from point p to the polyline, plus the index of the segment and
// the remaining length from the projection to the end. Used for live re-routing.
export function progressAlong(points, p) {
  let best = { dist: Infinity, seg: 0, t: 0 };
  for (let i = 0; i < points.length - 1; i++) {
    const a = points[i], b = points[i + 1];
    const vx = b.x - a.x, vz = b.z - a.z;
    const L2 = vx * vx + vz * vz || 1e-9;
    let t = ((p.x - a.x) * vx + (p.z - a.z) * vz) / L2;
    t = Math.max(0, Math.min(1, t));
    const qx = a.x + vx * t, qz = a.z + vz * t;
    const d = Math.hypot(p.x - qx, p.z - qz);
    if (d < best.dist) best = { dist: d, seg: i, t, x: qx, z: qz };
  }
  let remaining = 0;
  const { seg, t } = best;
  if (points.length > 1) {
    const a = points[seg], b = points[seg + 1];
    remaining += Math.hypot(b.x - a.x, b.z - a.z) * (1 - t);
    for (let i = seg + 1; i < points.length - 1; i++) {
      remaining += Math.hypot(points[i + 1].x - points[i].x, points[i + 1].z - points[i].z);
    }
  }
  return { ...best, remaining };
}

// Point-in-polygon on the floor plane (zones are [[x,z], ...]).
export function pointInPolygon(x, z, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, zi] = poly[i], [xj, zj] = poly[j];
    if ((zi > z) !== (zj > z) && x < ((xj - xi) * (z - zi)) / (zj - zi) + xi) inside = !inside;
  }
  return inside;
}
