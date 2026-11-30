#!/usr/bin/env python3
"""consistency.py — how well a reconstruction agrees with itself: reproject each frame's depth into a later frame
and compare depths where they overlap. Small numbers = consistent poses and depth (no drift).

    python scripts/consistency.py work/x/processed
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gen"))
import geometry as G  # noqa: E402

meta, fr = G.load_dataset(sys.argv[1])
dep = G.load_depth(sys.argv[1])
rng = np.random.default_rng(0)
H, W = int(meta.get("h", 900)), int(meta.get("w", 1600))


def check(i, j):
    fi, fj = fr[i], fr[j]
    if fi["name"] not in dep or fj["name"] not in dep:
        return None
    P = G.unproject(*dep[fj["name"]], fj["K"], fj["c2w"], (H, W), conf_q=0.3, max_pts=8000, rng=rng)
    w2c = np.linalg.inv(fi["c2w"])
    pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    K = fi["K"]
    u = K[0, 0] * pc[:, 0] / z + K[0, 2]
    v = K[1, 1] * pc[:, 1] / z + K[1, 2]
    d, c = dep[fi["name"]]
    h, w = d.shape
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if ok.mean() < 0.3:
        return None
    zi = d[(v[ok] * h / H).astype(int), (u[ok] * w / W).astype(int)]
    return np.median(np.abs(zi - z[ok]) / z[ok])


for gap in (1, 3, 8, 20, 40):
    errs = [e for i in range(0, len(fr) - gap, 2) if (e := check(i, i + gap)) is not None]
    if errs:
        print(f"gap {gap:2d}: {len(errs):3d} pairs, median rel depth disagreement {np.median(errs):.3f}, p90 {np.percentile(errs, 90):.3f}")
