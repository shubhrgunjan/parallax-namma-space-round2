#!/usr/bin/env python3
"""
make_synthetic_scene.py — Generate a synthetic "trained" indoor scene for testing.

Produces exactly what the GPU half of the pipeline would hand over, so the CPU half
(build_space.py + web app) can be tested on any laptop without capturing or training:

    <out>/splat.ply                                    3DGS PLY in nerfstudio's normalised frame
    <out>/processed/transforms.json                    capture camera poses (original COLMAP frame)
    <out>/processed/dataparser_transforms.json         original -> normalised transform

The venue is a 12 m x 9 m office floor: reception, corridor, two meeting rooms, a
lounge with sofas and a pantry. Deliberately, the splat is stored Z-up, rotated,
offset and at ~1/3 scale so build_space.py has to recover orientation and metric scale.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gsio import Gaussians, quat_from_matrix, quat_mul, save_gaussians_ply  # noqa: E402

RNG = np.random.default_rng(7)
SPACING = 0.055
CEILING = 2.8

# (x0, z0, x1, z1) wall segments in metres; doorways are gaps between segments.
WALLS = [
    # outer shell 12 x 9
    (0, 0, 12, 0), (0, 9, 12, 9), (0, 0, 0, 9), (12, 0, 12, 9),
    # corridor north wall at z=4 with doors into meeting rooms
    (0, 4, 1.5, 4), (2.5, 4, 5.5, 4), (6.5, 4, 8, 4),
    # wall between meeting rooms A/B
    (4, 0, 4, 4),
    # pantry partition (x=8 .. 12, z=0..4) with door
    (8, 0, 8, 1.5), (8, 2.5, 8, 4),
    # lounge divider half-wall on south side, z=6.5 from x=6 to 9
    (6, 6.5, 9, 6.5),
]

# (name, x0, z0, x1, z1, height, rgb)
BOXES = [
    ("Reception desk", 1.0, 6.8, 3.4, 7.6, 1.05, (0.75, 0.55, 0.35)),
    ("Meeting table A", 1.2, 1.3, 2.8, 2.5, 0.75, (0.55, 0.40, 0.28)),
    ("Meeting table B", 5.3, 1.2, 6.9, 2.6, 0.75, (0.55, 0.40, 0.28)),
    ("3-seater sofa", 9.2, 7.9, 11.6, 8.7, 0.85, (0.20, 0.35, 0.65)),
    ("2-seater sofa", 11.1, 5.2, 11.9, 6.8, 0.85, (0.65, 0.25, 0.25)),
    ("Coffee table", 9.8, 6.0, 10.8, 6.9, 0.45, (0.30, 0.25, 0.20)),
    ("Pantry counter", 10.8, 0.1, 11.9, 3.8, 0.95, (0.85, 0.85, 0.82)),
    ("Bookshelf", 4.4, 8.5, 6.4, 8.9, 2.0, (0.45, 0.30, 0.18)),
    ("Plant", 7.4, 4.5, 7.8, 4.9, 1.4, (0.20, 0.55, 0.25)),
]

ROOM_COLOURS = [  # wall colour by region test (x, z) -> rgb
    (lambda x, z: z < 4 and x < 4, (0.82, 0.86, 0.92)),
    (lambda x, z: z < 4 and 4 <= x < 8, (0.92, 0.88, 0.80)),
    (lambda x, z: z < 4 and x >= 8, (0.85, 0.92, 0.85)),
    (lambda x, z: True, (0.93, 0.93, 0.90)),
]


def grid(u0, u1, v0, v1):
    us = np.arange(u0 + SPACING / 2, u1, SPACING)
    vs = np.arange(v0 + SPACING / 2, v1, SPACING)
    U, V = np.meshgrid(us, vs)
    return U.ravel(), V.ravel()


def surface(points, normal, colours, thickness=0.004):
    """Flat disc-like gaussians lying on a surface with the given normal."""
    n = len(points)
    normal = np.asarray(normal, float)
    t1 = np.cross(normal, [0, 1, 0] if abs(normal[1]) < 0.9 else [1, 0, 0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(normal, t1)
    R = np.stack([t1, t2, normal], 1)  # local x,y,z -> world
    q = np.tile(quat_from_matrix(R), (n, 1))
    scales = np.column_stack([np.full(n, SPACING * 0.7), np.full(n, SPACING * 0.7), np.full(n, thickness)])
    jitter = RNG.normal(0, 0.004, (n, 3))
    return dict(means=points + jitter, scales=scales, quats=q,
                opacity=np.full(n, 0.95), rgb=np.clip(colours + RNG.normal(0, 0.008, (n, 3)), 0, 1))


def wall_colour(x, z):
    for test, c in ROOM_COLOURS:
        if test(x, z):
            return c


def build_scene():
    parts = []
    # Floor: wood-ish planks with stripes; ceiling plain
    u, v = grid(0, 12, 0, 9)
    plank = (np.floor(u / 0.2) % 2)[:, None]
    floor_rgb = np.where(plank, [0.62, 0.48, 0.33], [0.56, 0.42, 0.29]) * (0.9 + 0.2 * (np.sin(v * 7 + u) > 0.6))[:, None]
    tiles = (u > 8) & (v < 4)  # pantry tiles
    floor_rgb[tiles] = np.where(((np.floor(u[tiles] / 0.4) + np.floor(v[tiles] / 0.4)) % 2)[:, None], 0.9, 0.7)
    parts.append(surface(np.column_stack([u, np.zeros_like(u), v]), [0, 1, 0], floor_rgb))
    parts.append(surface(np.column_stack([u, np.full_like(u, CEILING), v]), [0, -1, 0], np.full((len(u), 3), 0.96)))

    for x0, z0, x1, z1 in WALLS:
        length = np.hypot(x1 - x0, z1 - z0)
        d = np.array([x1 - x0, z1 - z0]) / length
        s, y = grid(0, length, 0, CEILING)
        x, z = x0 + d[0] * s, z0 + d[1] * s
        normal = [-d[1], 0, d[0]]
        for side in (+1, -1):  # both faces, 6 cm apart
            off = 0.03 * side
            px, pz = x + normal[0] * off, z + normal[2] * off
            col = np.array([wall_colour(xx, zz) for xx, zz in zip(px[:: 50], pz[:: 50])])
            col = np.repeat(col, 50, 0)[: len(px)]
            # skirting board + a painted band for texture
            col[y < 0.1] = (0.35, 0.33, 0.30)
            col[(y > 1.0) & (y < 1.08)] *= 0.75
            parts.append(surface(np.column_stack([px, y, pz]), np.array(normal) * side, col))

    for _, x0, z0, x1, z1, hgt, rgb in BOXES:
        rgb = np.array(rgb)
        u, v = grid(x0, x1, z0, z1)
        parts.append(surface(np.column_stack([u, np.full_like(u, hgt), v]), [0, 1, 0], np.tile(rgb * 1.1, (len(u), 1))))
        for (ax0, az0, ax1, az1, nrm) in [(x0, z0, x1, z0, [0, 0, -1]), (x0, z1, x1, z1, [0, 0, 1]),
                                          (x0, z0, x0, z1, [-1, 0, 0]), (x1, z0, x1, z1, [1, 0, 0])]:
            length = np.hypot(ax1 - ax0, az1 - az0)
            s, y = grid(0, length, 0, hgt)
            t = s / length
            pts = np.column_stack([ax0 + (ax1 - ax0) * t, y, az0 + (az1 - az0) * t])
            shade = 0.75 + 0.25 * (y / hgt)
            parts.append(surface(pts, nrm, rgb[None, :] * shade[:, None]))

    # Floaters: hazy junk a real capture always has
    nf = 3000
    fl = dict(means=RNG.uniform([0, 0.2, 0], [12, 2.6, 9], (nf, 3)),
              scales=np.tile(RNG.uniform(0.02, 0.15, (nf, 1)), (1, 3)),
              quats=np.tile([1.0, 0, 0, 0], (nf, 1)),
              opacity=RNG.uniform(0.02, 0.25, nf), rgb=RNG.uniform(0.4, 0.9, (nf, 3)))
    parts.append(fl)

    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return Gaussians(cat["means"], cat["scales"], cat["quats"], cat["opacity"], cat["rgb"])


def capture_path():
    """A walk through every room at chest height, like the SOP prescribes."""
    waypoints = np.array([
        [2.0, 8.0], [2.0, 5.0], [2.0, 3.4], [0.7, 3.0], [0.7, 0.7], [3.3, 0.7], [3.3, 3.0], [2.0, 3.6], [2.0, 5.0],
        [6.0, 5.0], [6.0, 3.4], [7.4, 3.0], [7.4, 0.7], [4.6, 0.7], [4.6, 3.0], [6.0, 3.6], [6.0, 5.0],
        [7.2, 5.4], [7.2, 2.0], [9.5, 1.0], [9.8, 3.5], [8.6, 2.0], [7.2, 2.0], [7.2, 5.5],
        [9.3, 5.4], [9.3, 7.4], [10.6, 7.4], [8.0, 7.8], [5.0, 7.8], [2.5, 5.6],
    ])
    pts = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        n = max(2, int(np.linalg.norm(b - a) / 0.25))
        for t in np.linspace(0, 1, n, endpoint=False):
            pts.append(a + (b - a) * t)
    pts = np.array(pts)
    poses = []
    for i, p in enumerate(pts):
        nxt = pts[min(i + 3, len(pts) - 1)]
        fwd = np.array([nxt[0] - p[0], 0, nxt[1] - p[1]])
        if np.linalg.norm(fwd) < 1e-6:
            fwd = np.array([0, 0, -1.0])
        yaw_wobble = 0.6 * np.sin(i * 0.35)  # operator sweeps the phone left/right
        c, s_ = np.cos(yaw_wobble), np.sin(yaw_wobble)
        fwd = np.array([c * fwd[0] - s_ * fwd[2], 0, s_ * fwd[0] + c * fwd[2]])
        fwd /= np.linalg.norm(fwd)
        fwd[1] = -0.15
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        c2w = np.eye(4)
        c2w[:3, 0], c2w[:3, 1], c2w[:3, 2] = right, up, -fwd
        c2w[:3, 3] = [p[0], 1.4 + RNG.normal(0, 0.03), p[1]]
        poses.append(c2w)
    return np.array(poses)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="test/sample_scene")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "processed"), exist_ok=True)

    g = build_scene()
    poses = capture_path()

    # metric Y-up world  ->  nerfstudio normalised frame (Z-up, rotated, ~1/3 scale, offset)
    k = 0.31
    yaw = np.radians(23)
    Rz_up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # Y-up -> Z-up
    Ryaw = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    A = Ryaw @ Rz_up
    off = np.array([-1.7, -1.3, -0.45])
    to_norm = lambda p: k * (p @ A.T) + off  # noqa: E731

    g.means = to_norm(g.means).astype(np.float32)
    g.scales = (g.scales * k).astype(np.float32)
    g.quats = quat_mul(quat_from_matrix(A), g.quats).astype(np.float32)
    save_gaussians_ply(os.path.join(a.out, "splat.ply"), g)

    # Normalised frame -> "original COLMAP" frame, recorded as the dataparser transform
    # p_norm = sc * (Rt @ p_orig + tt)
    sc = 0.5
    th = np.radians(-40)
    Rt = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    tt = np.array([0.2, -0.4, 1.1])
    frames = []
    for i, c2w in enumerate(poses):
        p_norm = to_norm(c2w[:3, 3][None])[0]
        r_norm = A @ c2w[:3, :3]
        m = np.eye(4)
        m[:3, :3] = Rt.T @ r_norm
        m[:3, 3] = Rt.T @ (p_norm / sc - tt)
        frames.append({"file_path": f"images/frame_{i:05d}.jpg", "transform_matrix": m.tolist()})
    with open(os.path.join(a.out, "processed", "transforms.json"), "w") as f:
        json.dump({"camera_model": "OPENCV", "frames": frames}, f)
    with open(os.path.join(a.out, "processed", "dataparser_transforms.json"), "w") as f:
        json.dump({"transform": np.column_stack([Rt, tt]).tolist(), "scale": sc}, f, indent=1)

    # Ground-truth POIs in metric world coordinates (used by the demo + tests)
    with open(os.path.join(a.out, "ground_truth.json"), "w") as f:
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = k * A, off
        json.dump({"metres_per_unit": 1 / k, "world_to_splat": M.tolist(),
                   "boxes": [b[:5] for b in BOXES], "walls": WALLS}, f, indent=1)

    print(f"✅ {len(g):,} gaussians, {len(poses)} cameras -> {a.out}")


if __name__ == "__main__":
    main()
