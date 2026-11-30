#!/usr/bin/env python3
"""
build_space.py — Turn a trained Gaussian Splat into a Parallax web scene.

Takes the raw `splat.ply` exported by nerfstudio (arbitrary scale, arbitrary
orientation) and produces everything the web app needs:

    <out>/scene.splat        compact splat, metric units, Y-up, floor at y = 0
    <out>/nav.json           2-D walkability grid (floor minus obstacles)
    <out>/scene.json         manifest: spawn point, bounds, capture path, files
    <out>/pois.json          POI list (created empty; never overwritten)
    <out>/nav_preview.png    debug image of the grid + capture path

How the geometry is recovered
-----------------------------
1. Up vector      — average camera "up" (from transforms.json) or +Z (nerfstudio default).
2. Floor plane    — RANSAC for the largest near-horizontal plane *below the cameras*,
                    refined by least squares.
3. Metric scale   — the SOP fixes capture height (phone at chest, ~1.4 m), so
                    scale = capture_height / median(camera height above floor).
                    Override with --scale when you measured something instead.
4. Wall alignment — dominant wall direction from the obstacle map so grid cells line up
                    with walls (crisper corridors, straighter paths).
5. Walkability    — floor evidence (splats near y=0) + capture trajectory (where the
                    operator physically walked), minus obstacles (splats between
                    --obstacle-min and --obstacle-max height), inflated by agent radius.

Usage
-----
    python scripts/build_space.py \
        --splat outputs/splat/splat.ply \
        --processed data/processed \
        --out web/public/scenes/my_home --name "My Home"
"""

import argparse
import base64
import json
import os
import struct
import shutil
import sys
import zlib
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gsio import load_gaussians, save_splat, transform_gaussians  # noqa: E402

FREE, WALK = 1, 2


# ─── Cameras ────────────────────────────────────────────────────────────────────

def load_cameras(processed_dir, training_dir=None):
    """Return (positions, ups, forwards) of the capture cameras in the splat's frame.

    nerfstudio trains in a normalised frame: p' = scale * (T @ p). That transform is
    saved as dataparser_transforms.json next to the training config.
    """
    tf_path = os.path.join(processed_dir, "transforms.json")
    if not os.path.exists(tf_path):
        return None
    with open(tf_path) as f:
        meta = json.load(f)
    frames = meta["frames"]
    c2w = np.array([fr["transform_matrix"] for fr in frames], np.float64)[:, :3, :]
    # nerfstudio saves dataparser_transforms as (pose transform) @ applied_transform, i.e. from the
    # original COLMAP frame, but transforms.json poses already have applied_transform baked in.
    applied = meta.get("applied_transform")
    if applied is None and os.path.isdir(os.path.join(processed_dir, "colmap", "sparse", "0")):
        applied = [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0]]  # nerfstudio's legacy default
    A = np.array(applied, np.float64) if applied is not None else None

    dp = None
    search = [training_dir] if training_dir else []
    search.append(processed_dir)
    for root in search:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            if "dataparser_transforms.json" in files:
                dp = os.path.join(dirpath, "dataparser_transforms.json")
                break
        if dp:
            break
    if dp:
        with open(dp) as f:
            d = json.load(f)
        T = np.array(d["transform"], np.float64)
        s = float(d["scale"])
        R, t = T[:, :3], T[:, 3]
        if A is not None:  # undo the applied_transform folded into T: T = [Rp|tp] @ [Ra|ta]
            Ra, ta = A[:, :3], A[:, 3]
            Rp = R @ Ra.T
            t = t - Rp @ ta
            R = Rp
        pos = s * (c2w[:, :, 3] @ R.T + t)
        rot = np.einsum("ij,njk->nik", R, c2w[:, :, :3])
        print(f"  cameras: {len(pos)} (normalised with {os.path.relpath(dp)})")
    else:
        pos, rot = c2w[:, :, 3], c2w[:, :, :3]
        print(f"  cameras: {len(pos)} (no dataparser_transforms.json found — assuming splat"
              " is in the transforms.json frame)")
    ups = rot[:, :, 1]          # OpenGL camera: +Y up, -Z forward
    fwd = -rot[:, :, 2]
    return pos, ups, fwd


# ─── Geometry helpers ──────────────────────────────────────────────────────────

def _has_dataparser(processed_dir, training_dir):
    for root in (training_dir, processed_dir):
        if root and os.path.isdir(root):
            for _, _, files in os.walk(root):
                if "dataparser_transforms.json" in files:
                    return True
    return False


def choose_spawn(walk, obstacle, path, origin, cell):
    """Start where the view is open: the walkable cell near the capture path with the most clearance, facing
    the direction with the longest free line of sight. (The first frame is often filmed against a door frame
    or wall that only a handful of frames see, so starting there is the worst first impression.)"""
    rows, cols = walk.shape
    clear = np.zeros(walk.shape, np.float64)
    m = walk.copy()
    for r in range(1, 40):  # clearance by repeated erosion (cells)
        if not m.any():
            break
        clear[m] = r
        m = erode(m, 1)
    pc = np.floor((path - origin) / cell).astype(int)
    ok = (pc[:, 0] >= 0) & (pc[:, 0] < cols) & (pc[:, 1] >= 0) & (pc[:, 1] < rows)
    near = dilate(np.isin(np.arange(rows * cols).reshape(rows, cols),
                          (pc[ok, 1] * cols + pc[ok, 0])), max(1, round(0.5 / cell)))
    score = clear * near
    if score.max() <= 0:
        p0 = path[0]
        return [float(p0[0]), float(p0[1])], 0.0
    zr, xc = np.unravel_index(np.argmax(score), score.shape)
    best, yaw0 = -1, 0.0
    for k in range(32):  # longest free line of sight
        yaw = 2 * np.pi * k / 32
        dx, dz = -np.sin(yaw), -np.cos(yaw)  # viewer yaw convention: forward = (-sin, -cos)
        dist = 0
        for step in range(1, 200):
            x, z = int(round(xc + dx * step)), int(round(zr + dz * step))
            if not (0 <= x < cols and 0 <= z < rows) or obstacle[z, x]:
                break
            dist = step
        if dist > best:
            best, yaw0 = dist, yaw
    sx, sz = origin[0] + (xc + 0.5) * cell, origin[1] + (zr + 0.5) * cell
    print(f"  spawn: {clear[zr, xc] * cell:.1f} m clearance, {best * cell:.1f} m open view")
    return [float(sx), float(sz)], float(yaw0)


def rotation_between(a, b):
    """Rotation matrix taking unit vector a onto unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def fit_floor(points, up, inlier_tol, max_tilt_deg=20, iters=600, rng=None):
    """RANSAC the plane with most inliers whose normal is within max_tilt of `up`."""
    rng = rng or np.random.default_rng(0)
    cos_tilt = np.cos(np.radians(max_tilt_deg))
    best_n, best_d, best_count = None, None, -1
    sample = points if len(points) <= 200_000 else points[rng.choice(len(points), 200_000, False)]
    for _ in range(iters):
        p = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        if np.dot(n, up) < 0:
            n = -n
        if np.dot(n, up) < cos_tilt:
            continue
        d = -np.dot(n, p[0])
        count = int(np.count_nonzero(np.abs(sample @ n + d) < inlier_tol))
        if count > best_count:
            best_n, best_d, best_count = n, d, count
    if best_n is None:
        raise RuntimeError("Could not find a floor plane — pass --up explicitly")
    # Least-squares refinement on the full inlier set
    inl = points[np.abs(points @ best_n + best_d) < inlier_tol]
    c = inl.mean(0)
    _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
    n = vt[2] if np.dot(vt[2], up) > 0 else -vt[2]
    return n, -float(np.dot(n, c)), len(inl)


def dominant_wall_angle(xz, res=0.05):
    """Yaw (radians, in [0, pi/2)) that best aligns wall points with the X/Z axes.

    Walls become sharp spikes in the 1-D x and z histograms when aligned, so we pick
    the rotation that maximises histogram "peakiness" (sum of squared bin counts).
    """
    best, best_score = 0.0, -1.0
    for coarse in (True, False):
        cands = (np.radians(np.arange(0, 90, 1.0)) if coarse
                 else best + np.radians(np.arange(-1, 1.01, 0.1)))
        for th in cands:
            c, s = np.cos(th), np.sin(th)
            u = xz[:, 0] * c + xz[:, 1] * s
            v = -xz[:, 0] * s + xz[:, 1] * c
            score = 0.0
            for w in (u, v):
                hist = np.bincount(((w - w.min()) / res).astype(int))
                score += float((hist.astype(np.float64) ** 2).sum())
            if score > best_score:
                best, best_score = th, score
    return float(np.mod(best, np.pi / 2))


# ─── Grid morphology ───────────────────────────────────────────────────────────

def disk_offsets(r):
    r = int(np.ceil(r))
    return [(dz, dx) for dz in range(-r, r + 1) for dx in range(-r, r + 1) if dx * dx + dz * dz <= r * r]


def shift(img, dz, dx):
    out = np.zeros_like(img)
    h, w = img.shape
    zs, ze = max(dz, 0), h + min(dz, 0)
    xs, xe = max(dx, 0), w + min(dx, 0)
    out[zs:ze, xs:xe] = img[zs - dz:ze - dz, xs - dx:xe - dx]
    return out


def dilate(img, r):
    if r <= 0:
        return img.copy()
    out = np.zeros_like(img)
    for dz, dx in disk_offsets(r):
        out |= shift(img, dz, dx)
    return out


def erode(img, r):
    return ~dilate(~img, r)


def neighbour_count(img):
    acc = np.zeros(img.shape, np.int16)
    for dz in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dz or dx:
                acc += shift(img, dz, dx)
    return acc


def label_components(mask):
    labels = np.zeros(mask.shape, np.int32)
    h, w = mask.shape
    cur = 0
    for z0, x0 in zip(*np.nonzero(mask)):
        if labels[z0, x0]:
            continue
        cur += 1
        labels[z0, x0] = cur
        q = deque([(z0, x0)])
        while q:
            z, x = q.popleft()
            for nz, nx in ((z + 1, x), (z - 1, x), (z, x + 1), (z, x - 1)):
                if 0 <= nz < h and 0 <= nx < w and mask[nz, nx] and not labels[nz, nx]:
                    labels[nz, nx] = cur
                    q.append((nz, nx))
    return labels, cur


# ─── Output helpers ────────────────────────────────────────────────────────────

def write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[z].astype(np.uint8).tobytes() for z in range(h))

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


# ─── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--splat", required=True, help="Gaussian splat PLY (nerfstudio export or any 3DGS PLY)")
    p.add_argument("--processed", help="nerfstudio processed dir (transforms.json) for camera poses")
    p.add_argument("--training-dir", help="Training output dir (to find dataparser_transforms.json)")
    p.add_argument("--out", required=True, help="Output scene directory")
    p.add_argument("--name", default="Parallax", help="Display name of the venue")
    p.add_argument("--capture-height", type=float, default=1.4,
                   help="Phone height above floor during capture, metres (SOP: chest height)")
    p.add_argument("--scale", type=float, help="Explicit metres-per-unit (overrides camera-height scaling)")
    p.add_argument("--up", type=float, nargs=3, help="Up vector in splat coordinates (default: from cameras or +Z)")
    p.add_argument("--cell", type=float, default=0.10, help="Grid cell size, metres")
    p.add_argument("--agent-radius", type=float, default=0.25, help="Clearance kept from obstacles, metres")
    p.add_argument("--obstacle-min", type=float, default=0.15, help="Lowest height counted as obstacle, metres")
    p.add_argument("--obstacle-max", type=float, default=1.9, help="Highest height counted as obstacle, metres")
    p.add_argument("--obstacle-density", type=float, default=0.5,
                   help="A cell is an obstacle when its body-height splat density reaches this fraction"
                        " of the typical floor density (adapts to how dense the reconstruction is)")
    p.add_argument("--floor-tol", type=float, default=0.06, help="Floor band half-thickness, metres")
    p.add_argument("--min-opacity", type=float, default=0.01, help="Drop splats below this opacity in the web export")
    p.add_argument("--camera-clearance", type=float, default=0.3,
                   help="Drop splats within this many metres of the capture path (0 disables)")
    p.add_argument("--below-floor", type=float, default=0.05,
                   help="Drop splats more than this far below the floor, metres (reflections in glossy floors)")
    p.add_argument("--haze-scale", type=float, default=0.08,
                   help="Drop faint splats (opacity < 0.35) larger than this many metres: floaters/haze")
    p.add_argument("--max-splats", type=int, default=2_000_000, help="Keep at most this many splats (by importance)")
    p.add_argument("--no-align-walls", action="store_true", help="Skip rotating the grid to match walls")
    p.add_argument("--rasterize-mode", choices=("classic", "antialiased"), default="classic")
    p.add_argument("--walk-proxy", action="store_true", help="Infer a conservative walking grid from the photographed scene")
    p.add_argument("--photo", action="store_true", help="Preserve the trained appearance; no indoor floor/collider assumptions")
    return p.parse_args()


def build_photo_scene(a, g, cams):
    """Keep radiance in its original frame, including SH, and transform the viewer instead.

    A photographed object/outdoor capture does not establish a floor or metric scale.
    Normalise its camera path for comfortable controls without claiming measured metres.
    Navigation is an unrestricted compatibility grid, not an inferred collision map.
    """
    source_meta, source_frames = None, []
    if a.processed:
        with open(os.path.join(a.processed, "transforms.json")) as f:
            source_meta = json.load(f)
        if cams is not None and len(source_meta["frames"]) == len(cams[0]):
            order = sorted(range(len(cams[0])), key=lambda i: source_meta["frames"][i]["file_path"])
            cams = tuple(values[order] for values in cams)
            source_frames = [source_meta["frames"][i] for i in order]
    initial = len(source_frames) // 2 if source_frames else 0
    alignment = None
    if a.processed and getattr(a, "walk_proxy", False) and not a.up:
        alignment_path = os.path.join(a.processed, "photo_alignment.json")
        if os.path.isfile(alignment_path):
            with open(alignment_path) as f:
                alignment = json.load(f)
            supplied = np.asarray([alignment["up"], alignment["floorPoint"]], dtype=float)
            if supplied.shape != (2, 3) or not np.all(np.isfinite(supplied)) or np.linalg.norm(supplied[0]) < 1e-6:
                raise ValueError("Photographic floor alignment needs finite up and floor vectors")
            for i, frame in enumerate(source_frames):
                if frame["file_path"] == alignment.get("startImage"):
                    initial = i
                    break
    up = np.asarray(alignment["up"] if alignment else
                    (a.up if a.up else (cams[1].mean(0) if cams is not None else [0, 0, 1.0])))
    R = rotation_between(up, np.array([0, 1.0, 0]))
    anchor = cams[0] if cams is not None else g.means
    extent = np.max(np.diff(np.percentile(anchor, [10, 90], axis=0), axis=0))
    s = a.scale if a.scale else 8.0 / max(float(extent), 1e-6)
    centre = np.median(g.means[g.opacity >= np.median(g.opacity)], axis=0)
    t = -s * R @ centre
    if alignment:
        t[1] = -s * (R @ np.asarray(alignment["floorPoint"]))[1]
        print("[navigation] Aligned to the floor plane fitted from registered source views", flush=True)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = s * R, t
    W = s * (g.means @ R.T) + t
    lo, hi = np.percentile(W, [2, 98], axis=0)
    if cams is not None:
        path = s * (cams[0] @ R.T) + t
        pos = path[initial]
        forward = R @ cams[2][initial]
        target = pos + forward * max(float(np.linalg.norm(pos)), 2.0)
    else:
        path = np.empty((0, 3))
        target = (lo + hi) / 2
        pos = target + np.array([0, 0, max(float(np.linalg.norm(hi - lo)), 3.0)])
    # Keep the exact trained PLY: rotation of the scene object also rotates SH viewing directions.
    destination = os.path.join(a.out, "scene.ply")
    if os.path.realpath(a.splat) != os.path.realpath(destination):
        shutil.copyfile(a.splat, destination)
    # The compact copy supports older tools; the viewer always opens the full SH PLY.
    compact = transform_gaussians(g, R, t, s)
    save_splat(os.path.join(a.out, "scene.splat"), compact)
    cell = max(float(np.max(hi[[0, 2]] - lo[[0, 2]])) / 256, 0.1)
    origin = lo[[0, 2]] - 2
    cols, rows = np.maximum(1, np.ceil((hi[[0, 2]] - origin + 2) / cell).astype(int))
    nav = {"version": 1, "cellSize": cell, "originX": float(origin[0]), "originZ": float(origin[1]),
           "cols": int(cols), "rows": int(rows), "agentRadius": 0,
           "data": base64.b64encode(np.full((rows, cols), FREE | WALK, np.uint8).tobytes()).decode(),
           "collisionChecked": False}
    manifest = {"name": a.name, "units": "metres" if a.scale else "reconstruction",
                "splat": "scene.ply", "splatTransform": M.tolist(), "nav": "nav.json", "pois": "pois.json",
                "viewMode": "orbit", "nearPlane": 0.01 * s,
                "initialView": {"position": pos.tolist(), "target": target.tolist()},
                "spawn": {"position": pos.tolist(), "yaw": 0}, "eyeHeight": float(pos[1]),
                "bounds": {"min": lo.tolist(), "max": hi.tolist()}, "capturePath": path[:, [0, 2]].tolist(),
                "quality": {"warnings": ["Photographic scene: scale is uncalibrated and navigation is not collision checked."] if not a.scale else ["Navigation is not collision checked."]},
                "pipeline": {"splats": len(g), "source": os.path.basename(a.splat), "shPreserved": True,
                             "scaleSource": "explicit" if a.scale else "display normalization",
                             "splatToWorld": M.tolist(), "visualPruning": False}}
    if getattr(a, "rasterize_mode", "classic") == "antialiased":
        manifest["rasterizeMode"] = "antialiased"
    if source_frames:
        def fov(frame):
            height = frame.get("h", source_meta.get("h"))
            focal = frame.get("fl_y", source_meta.get("fl_y"))
            return float(np.degrees(2 * np.arctan(height / (2 * focal)))) if height and focal else 60.0
        manifest["fov"] = fov(source_frames[initial])
        manifest["preferredRenderer"] = "thor"
        manifest["capturePath3D"] = path.tolist()
        manifest["captureViews"] = [{"position": path[i].tolist(),
            "target": (path[i] + R @ cams[2][i] * 2).tolist(),
            "fov": fov(source_frames[i]), "sourceFrame": source_frames[i]["file_path"]}
            for i in range(0, len(path), max(1, int(np.ceil(len(path) / 200))))]
        manifest["spawn"].update(yaw=float(np.arctan2(-forward[0], -forward[2])),
                                  pitch=float(np.arcsin(np.clip(forward[1], -1, 1))))
        if alignment:
            manifest["eyeHeight"] = float(np.median(path[:, 1]))
            manifest["pipeline"]["floorAlignment"] = alignment.get("evidence", "fitted capture floor plane")
    for filename, data in [("scene.json", manifest), ("nav.json", nav)]:
        with open(os.path.join(a.out, filename), "w") as f:
            json.dump(data, f, indent=1)
    pois = os.path.join(a.out, "pois.json")
    if not os.path.exists(pois):
        with open(pois, "w") as f:
            json.dump([], f)
    if a.processed:
        from PIL import Image
        with open(os.path.join(a.processed, "transforms.json")) as f:
            source_meta = json.load(f)
        frame = source_frames[initial]["file_path"] if source_frames else source_meta["frames"][0]["file_path"]
        with Image.open(os.path.join(a.processed, frame)) as image:
            image.thumbnail((960, 540))
            image.save(os.path.join(a.out, "floorplan.png"))
    if getattr(a, "walk_proxy", False):
        from server.photo_nav import prepare
        try:
            result = prepare(a.out, a.out, floor_height=0.0 if alignment else None)
            print(f"[navigation] Inferred walking grid: {result['walkableCells']:,} cells")
        except ValueError as error:
            print(f"[navigation] Walking grid needs review: {error}")
    print(f"[6/6] Photo scene ready: {len(g):,} Gaussians, full SH, no visual pruning", flush=True)


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)

    print(f"[1/6] Loading {a.splat}")
    g = load_gaussians(a.splat)
    print(f"  {len(g):,} gaussians")

    cams = load_cameras(a.processed, a.training_dir) if a.processed else None
    if a.photo:
        build_photo_scene(a, g, cams)
        return

    # Geometry-bearing splats: opaque and not oversized blobs. "Opaque" is relative: splatfacto models are
    # mostly opaque, MCMC-trained ones (scripts/train_splat.py) build surfaces from many fainter splats
    size = g.scales.max(1)
    solid_thr = float(np.clip(np.percentile(g.opacity, 60), 0.1, 0.5))
    solid = (g.opacity > solid_thr) & (size <= np.percentile(size, 95))
    pts = g.means[solid].astype(np.float64)
    # Dense depth points from VGGT (same frame as the splat when it was trained by train_splat.py): far more
    # floor evidence than splats on a plain floor
    seed = os.path.join(a.processed, "sparse_pc.ply") if a.processed else None
    if seed and os.path.exists(seed) and not _has_dataparser(a.processed, a.training_dir):
        from gsio import read_ply
        v = read_ply(seed)
        seed_pts = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
        pts = np.vstack([pts, seed_pts])
        print(f"  + {len(seed_pts):,} depth points for floor/scale")

    print("[2/6] Finding the floor")
    if a.up:
        up = np.array(a.up, np.float64)
    elif cams is not None:
        up = cams[1].mean(0)
    else:
        up = np.array([0, 0, 1.0])
    up /= np.linalg.norm(up)

    h = pts @ up
    if cams is not None:
        cam_h = cams[0] @ up
        if not a.up and np.mean(h < np.median(cam_h)) < 0.05:
            # Almost nothing below the cameras: the pose convention flipped "up" (seen with COLMAP 4)
            print("  camera up points away from the scene — flipping it")
            up, h, cam_h = -up, -h, -cam_h
        cand = pts[h < np.median(cam_h)]
    else:
        cand = pts[h < np.median(h)]
    extent = np.percentile(h, 98) - np.percentile(h, 2)
    # The floor is the LOWEST substantial horizontal layer, not the biggest: sofa seats, beds and table tops
    # form a denser layer above it, and the floor itself is often sparse (plain or glossy tiles)
    hc = cand @ up
    bw = max(extent, 1e-6) / 80
    hist, edges = np.histogram(hc, bins=np.arange(hc.min(), hc.max() + bw, bw))
    sm = np.convolve(hist, np.ones(3) / 3, mode="same")
    peaks = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] >= 0.3 * sm.max()]
    band = cand
    if peaks:
        lvl = (edges[peaks[0]] + edges[peaks[0] + 1]) / 2
        band = cand[np.abs(hc - lvl) < 4 * bw]
        print(f"  floor layer: lowest of {len(peaks)} horizontal layers ({len(band):,} points)")
    n, d, n_in = fit_floor(band if len(band) > 200 else cand, up, inlier_tol=0.006 * max(extent, 1e-6) + 1e-9, rng=rng)
    tilt = np.degrees(np.arccos(np.clip(np.dot(n, up), -1, 1)))
    print(f"  floor normal {np.round(n, 3)} (tilt vs prior {tilt:.1f}°), {n_in:,} inliers")
    if tilt > 15 and cams is not None and not a.up:
        # RANSAC hit the tilt limit: the floor is barely reconstructed. Trust the camera up vector
        # and put the floor at the lowest dense layer of splats below the cameras.
        n, d = up, -float(np.percentile(cand @ up, 2))
        print("  floor poorly visible — using camera up and the lowest splat layer instead")

    print("[3/6] Metric scale")
    if a.scale:
        s = a.scale
        print(f"  using --scale {s}")
    elif cams is not None:
        heights = cams[0] @ n + d
        med = float(np.median(heights))
        if med <= 0:
            raise RuntimeError("Cameras are below the detected floor — pass --up to fix orientation")
        s = a.capture_height / med
        print(f"  median camera height {med:.4f} units -> {s:.4f} m/unit (capture height {a.capture_height} m)")
    else:
        s = 1.0
        print("  ⚠️  no cameras and no --scale: assuming the splat is already metric")

    # World frame: floor normal -> +Y, floor at y = 0
    R = rotation_between(n, np.array([0, 1.0, 0]))
    def to_world(p, R=R):
        w = s * (p @ R.T)
        w[:, 1] += s * d   # n·p + d = 0 on the floor  ->  y = s*(n·p + d)
        return w

    W = to_world(g.means.astype(np.float64))
    Wsolid = W[solid]
    cam_w = to_world(cams[0]) if cams is not None else None

    # Optional yaw so walls line up with the grid axes
    if not a.no_align_walls:
        band = Wsolid[(Wsolid[:, 1] > a.obstacle_min) & (Wsolid[:, 1] < a.obstacle_max)]
        if len(band) > 100:
            sub = band[rng.choice(len(band), min(len(band), 60_000), replace=False)]
            theta = dominant_wall_angle(sub[:, [0, 2]])
            c_, s_ = np.cos(theta), np.sin(theta)
            Ry = np.array([[c_, 0, s_], [0, 1, 0], [-s_, 0, c_]])  # undo the wall yaw in XZ
            R = Ry @ R
            print(f"  wall alignment: rotated {np.degrees(theta):.1f}° about Y")
            W = to_world(g.means.astype(np.float64), R)
            Wsolid = W[solid]
            cam_w = to_world(cams[0], R) if cams is not None else None

    print("[4/6] Building walkability grid")
    floor_pts = Wsolid[np.abs(Wsolid[:, 1]) < a.floor_tol]
    ref = floor_pts[:, [0, 2]]
    if cam_w is not None:
        ref = np.vstack([ref, cam_w[:, [0, 2]]])
    if cam_w is not None and len(floor_pts):
        # Low-parallax captures smear floor splats out along the view rays, tens of metres away:
        # keep floor evidence within a robust radius of where the camera was
        cxz = np.median(cam_w[:, [0, 2]], 0)
        dist = np.linalg.norm(floor_pts[:, [0, 2]] - cxz, axis=1)
        near = floor_pts[dist <= 2.5 * np.median(dist) + 1.0][:, [0, 2]]
        ref = np.vstack([near, cam_w[:, [0, 2]]])
    lo = np.percentile(ref, 1, 0) - 1.0
    hi = np.percentile(ref, 99, 0) + 1.0
    # Centre the venue on the origin
    centre = (lo + hi) / 2
    W[:, 0] -= centre[0]
    W[:, 2] -= centre[1]
    Wsolid = W[solid]
    floor_pts = Wsolid[np.abs(Wsolid[:, 1]) < a.floor_tol]
    if cam_w is not None:
        cam_w[:, 0] -= centre[0]
        cam_w[:, 2] -= centre[1]
    lo, hi = lo - centre, hi - centre

    cell = a.cell
    cols = int(np.ceil((hi[0] - lo[0]) / cell))
    rows = int(np.ceil((hi[1] - lo[1]) / cell))
    origin = lo

    def to_cell(xz):
        c = np.floor((xz - origin) / cell).astype(int)
        ok = (c[:, 0] >= 0) & (c[:, 0] < cols) & (c[:, 1] >= 0) & (c[:, 1] < rows)
        return c, ok

    # Floor evidence (also gives the reference splat density per cell)
    op_solid = g.opacity[solid]
    on_floor = np.abs(Wsolid[:, 1]) < a.floor_tol
    floor_hits = np.zeros((rows, cols), np.float64)
    c, ok = to_cell(floor_pts[:, [0, 2]])
    np.add.at(floor_hits, (c[ok, 1], c[ok, 0]), op_solid[on_floor][ok])
    floor = floor_hits > 0
    typical = float(np.median(floor_hits[floor])) if floor.any() else 1.0
    floor = erode(dilate(floor, 3), 2)  # close holes in sparsely textured floor

    # Obstacles: opacity-weighted hits in the body-height band
    band = (Wsolid[:, 1] > a.obstacle_min) & (Wsolid[:, 1] < a.obstacle_max)
    hits = np.zeros((rows, cols), np.float64)
    c, ok = to_cell(Wsolid[band][:, [0, 2]])
    np.add.at(hits, (c[ok, 1], c[ok, 0]), op_solid[band][ok])
    obstacle = hits >= a.obstacle_density * typical
    obstacle &= neighbour_count(obstacle) >= 2  # drop isolated floater cells

    # The operator physically walked along the camera path: that is ground truth free space
    walked = np.zeros((rows, cols), bool)
    if cam_w is not None:
        c, ok = to_cell(cam_w[:, [0, 2]])
        walked[c[ok, 1], c[ok, 0]] = True
        walked = dilate(walked, max(1, round(0.15 / cell)))
        floor |= walked
        obstacle &= ~walked

    free = floor & ~obstacle
    walk = ~dilate(~free, a.agent_radius / cell) & free

    # Keep the connected region the operator walked through (or the largest one)
    labels, nlab = label_components(walk)
    if nlab:
        if cam_w is not None and walked.any():
            ids, counts = np.unique(labels[walked & walk], return_counts=True)
            keep = set(ids[(ids > 0) & (counts >= 0.05 * counts.sum())].tolist())
            if not keep:  # the walked path itself didn't survive clearance: use the largest region
                sizes = np.bincount(labels.ravel())
                sizes[0] = 0
                keep = {int(np.argmax(sizes))}
        else:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            keep = {int(np.argmax(sizes))}
        walk = np.isin(labels, list(keep))
    if cam_w is not None:
        walk |= walked  # wherever the operator walked is walkable, whatever the reconstruction says
    print(f"  grid {cols}x{rows} @ {cell} m — free {free.mean():.0%}, walkable {walk.mean():.0%},"
          f" obstacles {obstacle.sum():,} cells")

    # Capture quality: tell the user when the reconstruction can't be trusted instead of silently
    # shipping a warped or unwalkable space
    warnings = []
    quality = {"walkablePct": round(100 * float(walk.mean()), 1),
               "walkableArea": round(float(walk.sum()) * cell * cell, 1),
               "size": [round(float(hi[0] - lo[0]), 1), round(float(hi[1] - lo[1]), 1)]}
    if cams is not None:
        cam_raw = cams[0]
        depth = float(np.median(np.linalg.norm(pts - np.median(cam_raw, 0), axis=1)))
        spread = float(np.linalg.norm(cam_raw.max(0) - cam_raw.min(0)))
        travel = float(np.linalg.norm(np.diff(cam_w[:, [0, 2]], axis=0), axis=1).sum())
        quality.update(baselineRatio=round(spread / max(depth, 1e-9), 3), cameraTravel=round(travel, 2))
        if spread / max(depth, 1e-9) < 0.25 or travel < 2.0:
            warnings.append(f"The camera barely moved ({travel:.1f} m walked, baseline {spread / max(depth, 1e-9):.2f}× "
                            "the scene depth): depth is unreliable and walls may bend. Walk through the space "
                            "instead of turning on the spot.")
    if walk.mean() < 0.05:
        warnings.append("Almost no walkable floor was found. Keep the floor in view while walking, with the lights on.")
    if max(quality["size"]) > 60:
        warnings.append(f"The space came out {quality['size'][0]:.0f} × {quality['size'][1]:.0f} m — the scale is "
                        "probably wrong. Re-capture at a steady chest height, or set the scale manually.")
    quality["warnings"] = warnings
    for w in warnings:
        print(f"  ⚠️  {w}")

    print("[5/6] Exporting web splat")
    gw = transform_gaussians(g, R, np.zeros(3), s)  # rotate + scale orientations/sizes
    gw.means = W.astype(np.float32)                 # positions already in the world frame
    keep = gw.opacity >= a.min_opacity
    haze = (gw.opacity < min(0.35, float(np.percentile(gw.opacity, 20)))) & (gw.scales.max(1) > a.haze_scale)
    keep &= ~haze
    print(f"  pruned {int(haze.sum()):,} haze/floater splats")
    ceiling = np.percentile(Wsolid[:, 1], 99.5) + 0.5
    # Nothing real is under the floor: what's there is reflections of a glossy floor and floaters, which you
    # could see (and seem to walk) beneath the room
    if cam_w is not None and a.camera_clearance > 0:
        # The phone (and the person holding it) occupied the capture path: anything there is a floater, and
        # it is exactly what fogs the view when you stand where the video was filmed
        from scipy.spatial import cKDTree
        near, _ = cKDTree(cam_w).query(gw.means, distance_upper_bound=a.camera_clearance)
        occupied = np.isfinite(near)
        print(f"  removed {int((occupied & keep).sum()):,} splats in the space the camera moved through")
        keep &= ~occupied
    below = gw.means[:, 1] < -a.below_floor
    print(f"  removed {int((below & keep).sum()):,} splats below the floor (reflections/floaters)")
    keep &= ~below & (gw.means[:, 1] < ceiling)
    keep &= (gw.means[:, 0] > lo[0] - 2) & (gw.means[:, 0] < hi[0] + 2)
    keep &= (gw.means[:, 2] > lo[1] - 2) & (gw.means[:, 2] < hi[1] + 2)
    gw = gw.subset(keep)
    if len(gw) > a.max_splats:
        imp = gw.scales.prod(1) * gw.opacity
        gw = gw.subset(np.argsort(-imp)[:a.max_splats])
    save_splat(os.path.join(a.out, "scene.splat"), gw)
    print(f"  {len(gw):,} splats -> scene.splat ({os.path.getsize(os.path.join(a.out, 'scene.splat')) / 1e6:.1f} MB)")

    print("[6/6] Writing manifest")
    layer = (free.astype(np.uint8) * FREE) | (walk.astype(np.uint8) * WALK)
    nav = {
        "version": 1, "cellSize": cell,
        "originX": float(origin[0]), "originZ": float(origin[1]),
        "cols": cols, "rows": rows,
        "agentRadius": a.agent_radius,
        "encoding": "base64-u8 row-major [row=z][col=x]; bit0=free floor, bit1=walkable (inflated)",
        "data": base64.b64encode(layer.tobytes()).decode("ascii"),
    }
    with open(os.path.join(a.out, "nav.json"), "w") as f:
        json.dump(nav, f)

    if cam_w is not None:
        path = cam_w[:, [0, 2]]
        spawn, yaw0 = choose_spawn(walk, obstacle, path, origin, cell)
    else:
        path = np.zeros((0, 2))
        zc, xc = np.nonzero(walk)
        i = len(zc) // 2
        spawn = [float(origin[0] + (xc[i] + 0.5) * cell), float(origin[1] + (zc[i] + 0.5) * cell)] if len(zc) else [0.0, 0.0]
        yaw0 = 0.0
    step = max(1, len(path) // 300)
    manifest = {
        "name": a.name,
        "units": "metres",
        "splat": "scene.splat",
        "nav": "nav.json",
        "pois": "pois.json",
        "eyeHeight": 1.6,
        "spawn": {"position": [spawn[0], 1.6, spawn[1]], "yaw": yaw0},
        "bounds": {"min": [float(lo[0]), 0.0, float(lo[1])], "max": [float(hi[0]), float(ceiling), float(hi[1])]},
        "capturePath": np.round(path[::step], 3).tolist(),
        "quality": quality,
        "pipeline": {
            "metresPerUnit": float(s), "splats": int(len(gw)), "source": os.path.basename(a.splat),
            # world = M @ [p_splat, 1]; lets anything in the reconstruction frame be mapped in
            "splatToWorld": np.vstack([np.column_stack([s * R, [-centre[0], s * d, -centre[1]]]),
                                       [0, 0, 0, 1]]).round(6).tolist(),
        },
    }
    with open(os.path.join(a.out, "scene.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    pois_path = os.path.join(a.out, "pois.json")
    if not os.path.exists(pois_path):
        with open(pois_path, "w") as f:
            json.dump([], f)

    img = np.full((rows, cols, 3), 30, np.uint8)
    img[free] = (120, 120, 120)
    img[walk] = (90, 200, 120)
    img[obstacle] = (200, 70, 60)
    if cam_w is not None:
        c, ok = to_cell(cam_w[:, [0, 2]])
        img[c[ok, 1], c[ok, 0]] = (70, 140, 255)
    img = np.repeat(np.repeat(img, 4, 0), 4, 1)  # 4 px per cell for readability
    write_png(os.path.join(a.out, "nav_preview.png"), img)

    # Clean floor plan for thumbnails: white floor, grey furniture/walls
    plan = np.full((rows, cols, 3), (238, 241, 244), np.uint8)
    plan[free] = (255, 255, 255)
    plan[dilate(obstacle, 0.5) & dilate(free, 1)] = (95, 99, 104)
    plan = np.repeat(np.repeat(plan, 4, 0), 4, 1)
    write_png(os.path.join(a.out, "floorplan.png"), plan)
    print(f"\n✅ Scene ready in {a.out}")


if __name__ == "__main__":
    main()
