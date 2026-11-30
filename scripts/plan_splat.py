#!/usr/bin/env python3
"""
plan_splat.py — the hybrid view layer: put the photo splat into the layout plan's frame (metres, Y up, floor at y = 0,
wall-aligned), so the splat you see and the plan's objects and colliders line up with no registration step.

    python scripts/plan_splat.py --ply work/x/splat.ply --graph work/x/understand/scene_graph.json --out scene/scene.splat

The splat is trained on the same cameras the layout used (processed/, VGGT + MapAnything metric), so the plan's
`world_from_vggt` similarity is the whole alignment. Then:
  * cleanup: near-invisible and oversized splats, and anything far outside the room (sky through windows, floaters)
  * check: the floor of the splat sits at y ≈ 0, and the plan's object footprints are full of splat. Written to
    <out>.check.json and printed as "[plansplat]" lines. An object box with almost no splat inside it means the
    two layers disagree there.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gsio import Gaussians, load_gaussians, save_splat, transform_gaussians  # noqa: E402


def similarity(T):
    """4x4 similarity (s * R | t) -> R, t, s."""
    M = np.asarray(T, np.float64)[:3, :3]
    s = float(np.cbrt(np.linalg.det(M)))
    return M / s, np.asarray(T, np.float64)[:3, 3], s


def in_polygon(xz, poly):
    """Ray casting, vectorised over points. poly: (K, 2) in x, z."""
    x, z = xz[:, 0], xz[:, 1]
    inside = np.zeros(len(xz), bool)
    px, pz = poly[:, 0], poly[:, 1]
    for i in range(len(poly)):
        x0, z0, x1, z1 = px[i - 1], pz[i - 1], px[i], pz[i]
        cross = (z0 > z) != (z1 > z)
        xi = x0 + (z - z0) * (x1 - x0) / np.where(z1 - z0 == 0, 1e-12, z1 - z0)
        inside ^= cross & (x < xi)
    return inside


# open furniture: what you see has gaps (under a table, between chair legs) that a footprint prism would fill
OPEN = {"table", "desk", "coffee table", "chair", "stool", "bench", "stand", "tripod", "easel", "trolley"}


def components_2d(cells):
    """4-connected components of a set of (i, j) grid cells -> list of lists."""
    left, out = set(cells), []
    while left:
        stack, comp = [left.pop()], []
        while stack:
            c = stack.pop()
            comp.append(c)
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (c[0] + d[0], c[1] + d[1])
                if n in left:
                    left.remove(n)
                    stack.append(n)
        out.append(comp)
    return out


def measured_hulls(P, o, band=0.08, min_pts=200, max_hulls=24):
    """Collision shape of an open object from the splats you see: slice its points into height bands, split each band
    into connected pieces on a 2D grid, merge pieces that continue straight up, one convex hull per piece (Rapier
    builds the hull from the points). A table becomes a top slab and four legs instead of a solid block.
    P: opaque splat centres inside the object's footprint and height range. Returns hull point lists, or None."""
    if len(P) < min_pts:
        return None
    cell = float(np.clip(max(o["size"][0], o["size"][2]) / 20, 0.025, 0.06))
    y0 = float(P[:, 1].min())
    k = np.floor((P[:, 1] - y0) / band).astype(int)
    pieces = []                                       # (band, cells, points)
    for b in np.unique(k):
        Q = P[k == b]
        ij = np.floor(Q[:, [0, 2]] / cell).astype(int)
        cells = {}
        for n, c in enumerate(map(tuple, ij)):
            cells.setdefault(c, []).append(n)
        for comp in components_2d([c for c, idx in cells.items() if len(idx) >= 2]):   # single strays aren't solid
            pts = Q[[n for c in comp for n in cells[c]]]
            if len(pts) >= 12:
                pieces.append((int(b), set(comp), pts))
    merged = []                                       # stack pieces whose footprints continue up
    for b, cells, pts in sorted(pieces, key=lambda p: p[0]):
        for m in merged:
            if m["top"] == b - 1 and len(cells & m["cells"]) >= 0.6 * max(len(cells), len(m["cells"])):   # same shape going up, not a leg meeting a top
                m["top"], m["cells"], m["pts"] = b, cells, np.vstack([m["pts"], pts])
                break
        else:
            merged.append({"top": b, "cells": cells, "pts": pts})
    merged = sorted(merged, key=lambda m: -len(m["pts"]))[:max_hulls]
    if not merged:
        return None
    hulls = []
    for m in merged:
        pts = m["pts"]
        lo, hi = pts.min(0), pts.max(0)
        thin = (hi - lo) < 0.03                       # a table top seen as one surface: give it 3 cm of body
        lo, hi = np.where(thin, lo - 0.015, lo), np.where(thin, hi + 0.015, hi)
        # the extreme points carry the hull; a capped sample keeps physics.json small
        ext = pts[np.unique(np.concatenate([np.argmin(pts, 0), np.argmax(pts, 0)]))]
        pick = pts[np.random.default_rng(0).choice(len(pts), min(40, len(pts)), replace=False)]
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        h = corners if thin.any() else np.vstack([ext, pick])   # flat pieces: their (padded) box
        hulls.append(np.round(h, 4).tolist())
    return hulls


def select(g, keep):
    return Gaussians(g.means[keep], g.scales[keep], g.quats[keep], g.opacity[keep], g.rgb[keep], None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True, help="splat trained on processed/ (scripts/train_splat.py)")
    ap.add_argument("--graph", required=True, help="layout plan (gen/layout.py scene_graph.json, version 2)")
    ap.add_argument("--out", required=True, help="output .splat in the plan frame")
    ap.add_argument("--margin", type=float, default=1.0, help="metres kept outside the floor outline")
    ap.add_argument("--min-opacity", type=float, default=0.02)
    ap.add_argument("--max-size", type=float, default=0.6, help="largest splat axis kept, metres")
    ap.add_argument("--physics", help="physics.json from gen/plan_scene.py: open furniture gets colliders measured "
                                      "from the splat (rewritten in place)")
    a = ap.parse_args()

    graph = json.load(open(a.graph))
    R, t, s = similarity(graph["world_from_vggt"])
    g = transform_gaussians(load_gaussians(a.ply), R, t, s)
    n0 = len(g.means)

    room = graph["room"]
    floor = np.asarray(room["floor_polygon"], np.float64)
    top = float(room.get("ceiling_height") or 3.0)
    lo, hi = floor.min(0) - a.margin, floor.max(0) + a.margin
    P = g.means
    keep = (g.opacity >= a.min_opacity) & (g.scales.max(1) <= a.max_size)
    keep &= (P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 2] > lo[1]) & (P[:, 2] < hi[1])
    keep &= (P[:, 1] > -0.4) & (P[:, 1] < top + 0.6)
    g = select(g, keep)
    P = g.means
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_splat(a.out, g)

    # ── check: do the two layers agree? ────────────────────────────────────────
    solid = g.opacity > 0.5
    over_floor = solid & in_polygon(P[:, [0, 2]], floor)
    low = P[over_floor & (P[:, 1] < 0.5), 1]
    floor_y = float(np.percentile(low, 10)) if len(low) > 100 else None      # the floor surface, not things on it
    density = over_floor.sum() / max(float(room.get("floor_area") or 1.0), 1e-3) / max(top, 1.0)   # splats per m³
    objs = []
    for o in graph["objects"]:
        fp = np.asarray(o.get("footprint") or [], np.float64)
        if len(fp) < 3:
            continue
        y0 = o["center"][1] - o["size"][1] / 2
        y1 = o["center"][1] + o["size"][1] / 2
        inside = solid & (P[:, 1] > y0 - 0.03) & (P[:, 1] < y1 + 0.03) & in_polygon(P[:, [0, 2]], fp)
        area = max(abs(np.dot(fp[:, 0], np.roll(fp[:, 1], 1)) - np.dot(fp[:, 1], np.roll(fp[:, 0], 1))) / 2, 1e-3)
        vol = area * max(o["size"][1], 0.05)
        objs.append({"id": o["id"], "label": o["label"], "splats": int(inside.sum()),
                     "fill": round(float(inside.sum() / vol / max(density, 1e-6)), 2)})
    fills = np.array([o["fill"] for o in objs]) if objs else np.zeros(0)
    check = {"splats_in": n0, "splats_out": int(len(P)), "scale": round(s, 4),
             "floor_y_m": None if floor_y is None else round(floor_y, 3),
             "objects": len(objs), "objects_filled": int((fills >= 0.5).sum()),
             "median_fill": round(float(np.median(fills)), 2) if len(fills) else None,
             "empty_objects": [f"{o['id']} {o['label']}" for o in objs if o["fill"] < 0.2], "per_object": objs}
    if a.physics and os.path.exists(a.physics):
        phys = json.load(open(a.physics))
        by_id = {o["id"]: o for o in graph["objects"]}
        shaped = 0
        for b in phys["bodies"]:
            o = by_id.get(b["node"])
            if o is None or o["label"] not in OPEN or len(o.get("footprint") or []) < 3:
                continue
            y0, y1 = o["center"][1] - o["size"][1] / 2, o["center"][1] + o["size"][1] / 2
            fp = np.asarray(o["footprint"], np.float64)
            fp = fp + 0.03 * np.sign(fp - fp.mean(0))       # a little margin: edges of the footprint are splat-thin
            inside = solid & (P[:, 1] > y0 - 0.02) & (P[:, 1] < y1 + 0.03) & in_polygon(P[:, [0, 2]], fp)
            hulls = measured_hulls(P[inside], o)
            if hulls:
                b["hulls"], b["shape"] = hulls, f"measured from the splat ({len(hulls)} parts)"
                shaped += 1
        json.dump(phys, open(a.physics, "w"))
        check["measured_colliders"] = shaped
        print(f"[plansplat] {shaped} open objects got colliders measured from the splat (tables, chairs, stands)",
              flush=True)
    json.dump(check, open(a.out + ".check.json", "w"), indent=1)
    print(f"[plansplat] {len(P):,} of {n0:,} splats kept · scale x{s:.3f} into the plan frame", flush=True)
    print(f"[plansplat] floor at y = {check['floor_y_m']} m (0 is perfect) · {check['objects_filled']}/{len(objs)} "
          f"object boxes filled · median fill {check['median_fill']} (1 = as dense as the room)", flush=True)
    if check["empty_objects"]:
        print(f"[plansplat] nearly empty boxes: {', '.join(check['empty_objects'][:12])}", flush=True)


if __name__ == "__main__":
    main()
