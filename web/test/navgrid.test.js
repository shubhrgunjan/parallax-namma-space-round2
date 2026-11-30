// Pathfinding tests against the synthetic demo venue (test/fixtures/demo).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { NavGrid, progressAlong, pointInPolygon } from "../engine/navgrid.js";

const dir = new URL("../../test/fixtures/demo/", import.meta.url);
const grid = new NavGrid(JSON.parse(readFileSync(new URL("nav.json", dir))));
const pois = JSON.parse(readFileSync(new URL("pois.json", dir)));
const scene = JSON.parse(readFileSync(new URL("scene.json", dir)));
const at = (id) => { const p = pois.find((q) => q.id === id).position; return { x: p[0], z: p[2] }; };
const spawn = { x: scene.spawn.position[0], z: scene.spawn.position[2] };

test("every POI is reachable from the spawn point", () => {
  for (const poi of pois) {
    const path = grid.findPath(spawn, at(poi.id));
    assert.ok(path, `no path to ${poi.name}`);
  }
});

test("paths never cross obstacles (every segment stays on walkable cells)", () => {
  for (const poi of pois) {
    const { points } = grid.findPath(spawn, at(poi.id));
    for (let i = 1; i < points.length - 1; i++) {
      assert.ok(grid.lineOfSight(points[i], points[i + 1]), `${poi.name}: segment ${i} crosses an obstacle`);
    }
  }
});

test("path detours around walls: longer than straight line between rooms", () => {
  const a = at("meeting-a"), b = at("meeting-b");
  const path = grid.findPath(a, b);
  const straight = Math.hypot(a.x - b.x, a.z - b.z);
  assert.ok(!grid.lineOfSight(grid.nearestWalkable(a.x, a.z), grid.nearestWalkable(b.x, b.z)));
  assert.ok(path.length > straight * 1.3, `path ${path.length.toFixed(2)} vs straight ${straight.toFixed(2)}`);
});

test("pathfinding is fast enough for live re-routing", () => {
  const t0 = performance.now();
  for (let k = 0; k < 20; k++) grid.findPath(spawn, at("pantry"));
  const ms = (performance.now() - t0) / 20;
  assert.ok(ms < 30, `${ms.toFixed(1)} ms per path`);
});

test("progressAlong reports remaining distance", () => {
  const pts = [{ x: 0, z: 0 }, { x: 4, z: 0 }, { x: 4, z: 3 }];
  const p = progressAlong(pts, { x: 2, z: 0.5 });
  assert.equal(p.seg, 0);
  assert.ok(Math.abs(p.remaining - 5) < 1e-9);
});

test("room zones contain their own centre", () => {
  for (const poi of pois.filter((q) => q.zone?.type === "polygon")) {
    assert.ok(pointInPolygon(poi.position[0], poi.position[2], poi.zone.points), poi.name);
  }
});

// a 3 m corridor (0.1 m cells) walled on every side, with a block across it leaving a gap of `gap` metres at one side
function corridor(gap) {
  const cols = 32, rows = 12, data = new Uint8Array(cols * rows);
  for (let z = 0; z < rows; z++) for (let x = 0; x < cols; x++) {
    const wall = x === 0 || z === 0 || x === cols - 1 || z === rows - 1;
    const blocked = x >= 14 && x <= 16 && z >= 1 + Math.round(gap / 0.1);
    data[z * cols + x] = wall || blocked ? 0 : 1;
  }
  // WALK: free and 0.25 m (3 cells) from anything not free, as nav_grid's erosion does
  const free = (x, z) => x >= 0 && z >= 0 && x < cols && z < rows && (data[z * cols + x] & 1);
  for (let z = 0; z < rows; z++) for (let x = 0; x < cols; x++) {
    let ok = !!free(x, z);
    for (let dz = -3; dz <= 3 && ok; dz++) for (let dx = -3; dx <= 3 && ok; dx++) if (Math.hypot(dx, dz) <= 3 && !free(x + dx, z + dz)) ok = false;
    if (ok) data[z * cols + x] |= 2;
  }
  return new NavGrid({ cellSize: 0.1, cols, rows, originX: 0, originZ: 0, data });
}

test("a corridor narrowed below a body's clearance still routes through a 0.5 m squeeze, flagged tight", () => {
  const g = corridor(0.5);
  const p = g.findPath({ x: 0.6, z: 0.6 }, { x: 2.6, z: 0.6 });
  assert.ok(p, "no route through a 0.5 m gap");
  assert.equal(p.tight, true);
  for (let i = 1; i < p.points.length; i++) assert.ok(g.lineOfSight(p.points[i - 1], p.points[i], 1), "route crosses the block");
});

test("no route through a gap no person fits (0.2 m)", () => {
  assert.equal(corridor(0.2).findPath({ x: 0.6, z: 0.6 }, { x: 2.6, z: 0.6 }), null);
});
