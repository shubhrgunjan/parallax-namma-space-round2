#!/usr/bin/env python3
"""
vggt_poses.py — camera poses + dense point cloud from VGGT (Meta, CVPR 2025), written as a nerfstudio dataset.

COLMAP needs texture to match: white walls, glossy floors, motion blur and WhatsApp-grade compression break its
feature tracks, so whole rooms drop out. VGGT predicts every frame's pose and depth in one forward pass, using the
whole sequence as context, so it keeps those frames. Its depth maps also give the splat trainer a dense starting
point on surfaces that SfM leaves empty (blank walls, floor).

    python scripts/vggt_poses.py --images work/x/frames_clean --out work/x/processed

Writes <out>/images/, <out>/transforms.json (OpenGL camera convention, per-frame intrinsics) and
<out>/sparse_pc.ply (confidence-filtered, voxel-downsampled seed points) and <out>/depth_prior.npz
(per-frame depth + confidence, used as geometry supervision by train_splat.py).
"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from PIL import Image

# facebook/VGGT-1B is CC BY-NC 4.0 (non-commercial). For commercial use, request facebook/VGGT-1B-Commercial
# on Hugging Face and point PARALLAX_VGGT_WEIGHTS at the downloaded file (or its URL).
WEIGHTS = os.environ.get("PARALLAX_VGGT_WEIGHTS", "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt")


def load_frames(paths, width=518):
    """Resize to width 518, height rounded to a multiple of 14 (VGGT patch size). Returns tensor + per-frame scale."""
    w0, h0 = Image.open(paths[0]).size
    w, h = width, max(14, round(h0 * width / w0 / 14) * 14)
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        if im.size != (w0, h0):
            raise SystemExit(f"frames must share one size ({p} is {im.size}, expected {(w0, h0)})")
        imgs.append(torch.from_numpy(np.asarray(im.resize((w, h), Image.BICUBIC))).permute(2, 0, 1))
    return torch.stack(imgs).float() / 255.0, (w0, h0), (w, h)


def run_vggt(images, chunk_note=print):
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    dev = "cuda"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    t0 = time.time()
    model = VGGT()
    state = torch.load(WEIGHTS, map_location="cpu") if os.path.exists(WEIGHTS) else \
        torch.hub.load_state_dict_from_url(WEIGHTS, map_location="cpu")
    model.load_state_dict(state.get("model", state) if isinstance(state, dict) and "model" in state else state)
    model.eval().to(dev)
    chunk_note(f"VGGT loaded in {time.time() - t0:.0f}s")
    t0 = time.time()
    with torch.no_grad():
        x = images.to(dev)[None]
        with torch.autocast("cuda", dtype=dtype):
            tokens, ps_idx = model.aggregator(x)
        pose_enc = model.camera_head(tokens)[-1]
        extri, intri = pose_encoding_to_extri_intri(pose_enc, x.shape[-2:])
        depth, conf = model.depth_head(tokens, x, ps_idx)
    chunk_note(f"VGGT inference on {images.shape[0]} frames in {time.time() - t0:.0f}s")
    out = [t.squeeze(0).float().cpu().numpy() for t in (extri, intri, depth, conf)]
    del model, tokens
    torch.cuda.empty_cache()
    return out


def write_ply(path, xyz, rgb):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = xyz, rgb
        f.write(rec.tobytes())


def temporal_outliers(extri, window=3, k=6.0, max_rot_deg=35.0):
    """Frames whose pose jumps away from their neighbours in time. A walking video can't teleport: these are
    frames VGGT couldn't place (blank wall, pure glare, heavy blur). Returns a boolean mask of frames to drop."""
    R = extri[:, :, :3]
    C = -np.einsum("nji,nj->ni", R, extri[:, :, 3])  # camera centres
    n = len(C)
    step = np.linalg.norm(np.diff(C, axis=0), axis=1)
    typical = float(np.median(step)) + 1e-9
    bad = np.zeros(n, bool)
    for i in range(n):
        nb = [j for j in range(max(0, i - window), min(n, i + window + 1)) if j != i]
        dev = np.linalg.norm(C[i] - np.median(C[nb], axis=0))
        # rotation vs the temporal neighbours: angle between viewing directions
        f = R[i][2]
        ang = np.degrees(np.arccos(np.clip(np.median([f @ R[j][2] for j in nb]), -1, 1)))
        bad[i] = dev > k * typical * max(2, window / 2) or ang > max_rot_deg
    return bad


def refine_with_ba(img_dir, names, extri, intri, size, work, log=print):
    """Bundle-adjust VGGT poses with COLMAP: SIFT matches, triangulate with VGGT poses fixed, then BA.

    VGGT poses are good globally but jitter by a few pixels at full resolution, which blurs the splats. BA
    fixes that wherever there is texture; frames with no matches keep their VGGT pose. The result is aligned
    back onto the VGGT cameras (similarity transform) so the depth priors stay in the same units.
    Returns (extri, intri) at full resolution, or None when BA isn't usable.
    """
    import sqlite3
    import subprocess

    w0, h0 = size
    os.makedirs(work, exist_ok=True)
    db = os.path.join(work, "database.db")
    if os.path.exists(db):
        os.remove(db)
    K = np.median(intri, 0)
    fe_help = subprocess.run(["colmap", "feature_extractor", "-h"], capture_output=True, text=True).stdout
    sect = ("FeatureExtraction", "FeatureMatching") if "FeatureExtraction.use_gpu" in fe_help else ("SiftExtraction", "SiftMatching")

    def run(*cmd):
        r = subprocess.run(["colmap", *cmd], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"colmap {cmd[0]} failed: {(r.stdout + r.stderr)[-400:]}")

    run("feature_extractor", "--database_path", db, "--image_path", img_dir, "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", "PINHOLE",
        "--ImageReader.camera_params", f"{K[0, 0]},{K[1, 1]},{K[0, 2]},{K[1, 2]}", f"--{sect[0]}.use_gpu", "1")
    run("exhaustive_matcher" if len(names) <= 300 else "sequential_matcher", "--database_path", db,
        f"--{sect[1]}.use_gpu", "1")
    con = sqlite3.connect(db)
    ids = {n: (i, c) for i, n, c in con.execute("SELECT image_id, name, camera_id FROM images")}
    con.close()
    txt = os.path.join(work, "init")
    os.makedirs(txt, exist_ok=True)
    cam_id = next(iter(ids.values()))[1]
    with open(os.path.join(txt, "cameras.txt"), "w") as f:
        f.write(f"{cam_id} PINHOLE {w0} {h0} {K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}\n")
    with open(os.path.join(txt, "images.txt"), "w") as f:
        for n, E in zip(names, extri):
            q = quat_wxyz(E[:, :3])
            f.write(f"{ids[n][0]} {q[0]} {q[1]} {q[2]} {q[3]} {E[0, 3]} {E[1, 3]} {E[2, 3]} {cam_id} {n}\n\n")
    open(os.path.join(txt, "points3D.txt"), "w").close()
    tri, ba, out = (os.path.join(work, d) for d in ("tri", "ba", "ba_txt"))
    for d in (tri, ba, out):
        os.makedirs(d, exist_ok=True)
    run("point_triangulator", "--database_path", db, "--image_path", img_dir, "--input_path", txt, "--output_path", tri)
    run("bundle_adjuster", "--input_path", tri, "--output_path", ba,
        "--BundleAdjustment.refine_principal_point", "0", "--BundleAdjustment.refine_extra_params", "0")
    run("model_converter", "--input_path", ba, "--output_path", out, "--output_type", "TXT")

    cam = open(os.path.join(out, "cameras.txt")).read().split("\n")
    fx, fy, cx, cy = map(float, [l for l in cam if l and not l.startswith("#")][0].split()[4:8])
    lines = [l for l in open(os.path.join(out, "images.txt")) if l.strip() and not l.startswith("#")][::2]
    by_name = {}
    for l in lines:
        v = l.split()
        by_name[v[9]] = (np.array(list(map(float, v[1:5]))), np.array(list(map(float, v[5:8]))))
    npts = sum(1 for l in open(os.path.join(out, "points3D.txt")) if l.strip() and not l.startswith("#"))
    log(f"BA: {len(by_name)}/{len(names)} frames refined, {npts:,} triangulated points, f={fx:.1f}")
    if len(by_name) < 0.5 * len(names) or npts < 500:
        log("BA had too little to work with — keeping VGGT poses")
        return None

    # Similarity transform BA -> VGGT world, fitted on camera centres (Umeyama)
    centre = lambda E: -E[:, :3].T @ E[:, 3]  # noqa: E731
    ref = np.array([centre(E) for n, E in zip(names, extri) if n in by_name])
    E_ba = {n: np.hstack([quat_to_R(q), t[:, None]]) for n, (q, t) in by_name.items()}
    src = np.array([centre(E_ba[n]) for n in names if n in by_name])
    mu_s, mu_r = src.mean(0), ref.mean(0)
    U, S, Vt = np.linalg.svd((ref - mu_r).T @ (src - mu_s) / len(src))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Rs = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((src - mu_s) ** 2).sum(1).mean()
    ts = mu_r - s * Rs @ mu_s
    out_e = []
    for n, E in zip(names, extri):
        if n not in E_ba:
            out_e.append(E)
            continue
        R, t = E_ba[n][:, :3], E_ba[n][:, 3]
        # world_vggt = s Rs world_ba + ts; camera frame rescaled by s so depths stay in VGGT units
        R2 = R @ Rs.T
        t2 = s * t - R2 @ ts
        out_e.append(np.hstack([R2, t2[:, None]]))
    resid = np.linalg.norm(np.array([centre(E) for n, E in zip(names, out_e) if n in E_ba]) - ref, axis=1)
    log(f"BA vs VGGT camera centres: median shift {np.median(resid):.4f}, scale {s:.3f}")
    Kf = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    return np.array(out_e), np.repeat(Kf[None], len(names), 0)


def quat_wxyz(R):
    q = np.empty(4)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q[:] = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q)


def quat_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf-percentile", type=float, default=35,
                    help="drop the least confident depth pixels (sky, glare, blur), per frame")
    ap.add_argument("--max-points", type=int, default=600_000)
    ap.add_argument("--no-ba", action="store_true", help="skip COLMAP bundle adjustment of the VGGT poses")
    a = ap.parse_args()

    names = sorted(f for f in os.listdir(a.images) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if len(names) < 3:
        raise SystemExit("need at least 3 frames")
    paths = [os.path.join(a.images, n) for n in names]
    images, (w0, h0), (w, h) = load_frames(paths)
    print(f"[vggt] {len(names)} frames {w0}x{h0} -> {w}x{h}", flush=True)
    extri, intri, depth, conf = run_vggt(images, lambda m: print(f"[vggt] {m}", flush=True))
    depth = depth[..., 0]
    bad = temporal_outliers(extri)
    if bad.any() and bad.sum() < 0.3 * len(names):
        print(f"[vggt] dropped {int(bad.sum())} frames whose pose jumps away from their neighbours "
              f"(blank wall / glare / blur): {[names[i] for i in np.nonzero(bad)[0]][:12]}", flush=True)
        keep = ~bad
        names = [n for n, k in zip(names, keep) if k]
        paths = [p for p, k in zip(paths, keep) if k]
        images, extri, intri, depth, conf = images[keep], extri[keep], intri[keep], depth[keep], conf[keep]

    # Dense points: unproject confident depth, colour from the frame
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    pts, cols = [], []
    for i in range(len(names)):
        K, E = intri[i], extri[i]
        keep = conf[i] >= np.percentile(conf[i], a.conf_percentile)
        z = depth[i][keep]
        cam = np.stack([(xs[keep] - K[0, 2]) / K[0, 0] * z, (ys[keep] - K[1, 2]) / K[1, 1] * z, z], 1)
        R, t = E[:, :3], E[:, 3]
        pts.append((cam - t) @ R)  # world = R^T (cam - t)
        cols.append((images[i].permute(1, 2, 0).numpy()[keep] * 255).astype(np.uint8))
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    # Voxel downsample so the seed cloud is even, not dominated by close-up frames
    extent = np.percentile(pts, 98, 0) - np.percentile(pts, 2, 0)
    voxel = float(np.cbrt(np.prod(np.maximum(extent, 1e-6)) / a.max_points))
    _, first = np.unique(np.floor(pts / voxel).astype(np.int64), axis=0, return_index=True)
    pts, cols = pts[first], cols[first]
    print(f"[vggt] {len(pts):,} seed points (voxel {voxel:.4f})", flush=True)

    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    sx, sy = w0 / w, h0 / h
    K_full = intri.copy()
    K_full[:, 0] *= sx
    K_full[:, 1] *= sy
    E_out = extri
    if not a.no_ba:
        try:
            r = refine_with_ba(a.images, names, extri, K_full, (w0, h0), os.path.join(a.out, "colmap_ba"),
                               lambda m: print(f"[vggt] {m}", flush=True))
            if r is not None:
                E_out, K_full = r
        except Exception as e:  # noqa: BLE001 — BA is an improvement, never a requirement
            print(f"[vggt] BA skipped: {str(e)[:300]}", flush=True)
    frames = []
    for i, n in enumerate(names):
        shutil.copy(paths[i], os.path.join(a.out, "images", n))
        c2w = np.eye(4)
        c2w[:3, :3] = E_out[i][:, :3].T
        c2w[:3, 3] = -E_out[i][:, :3].T @ E_out[i][:, 3]
        c2w[:3, 1:3] *= -1  # OpenCV -> OpenGL (nerfstudio)
        K = K_full[i]
        frames.append({"file_path": f"images/{n}", "transform_matrix": c2w.tolist(),
                       "fl_x": float(K[0, 0]), "fl_y": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2])})
    write_ply(os.path.join(a.out, "sparse_pc.ply"), pts.astype(np.float32), cols)
    # Depth priors for the splat trainer (same world units as the poses)
    np.savez_compressed(os.path.join(a.out, "depth_prior.npz"), names=np.array(names),
                        depth=depth.astype(np.float16), conf=conf.astype(np.float16))
    meta = {"camera_model": "OPENCV", "w": w0, "h": h0, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
            "frames": frames, "ply_file_path": "sparse_pc.ply", "pose_source": "vggt"}
    with open(os.path.join(a.out, "transforms.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[vggt] wrote {len(frames)} cameras -> {a.out}/transforms.json", flush=True)


if __name__ == "__main__":
    sys.exit(main())
