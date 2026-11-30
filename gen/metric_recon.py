#!/usr/bin/env python3
"""
metric_recon.py — metric camera poses and depth for the layout engineer: MapAnything (Meta, Apache-2.0 weights).

    python gen/metric_recon.py --images work/x/frames_clean --out work/x/processed

VGGT is up to scale, and the old pipeline guessed the scale from an assumed phone height — every size and distance in
the scene was off by however wrong that guess was. MapAnything regresses metric geometry directly from the images
(43 s for 160 frames on Thor). Writes the same dataset format as scripts/vggt_poses.py (images/, transforms.json with
OpenGL camera-to-world, depth_prior.npz with depth+confidence, sparse_pc.ply), plus "metric": true.
"""

import argparse
import glob
import json
import os
import sys
import shutil
import tempfile
import time

import numpy as np
from PIL import Image

W_IN, H_IN = 518, 294          # MapAnything's native 518 mapping for 16:9 (multiples of its 14 px patches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--scale", help="an existing VGGT dataset: keep its (more consistent) geometry, make it metric")
    a = ap.parse_args()
    if a.scale:
        return metric_scale(a.scale, a.max_frames)
    import torch
    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images

    t0 = time.time()
    files = sorted(f for f in glob.glob(os.path.join(a.images, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if len(files) > a.max_frames:
        files = [files[int(i)] for i in np.linspace(0, len(files) - 1, a.max_frames)]
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    tmp = tempfile.mkdtemp()
    names, full_hw = [], None
    for i, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        s = min(1.0, a.max_side / max(im.size))
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        full_hw = (im.height, im.width)
        n = f"img_{i:05d}.jpg"
        im.save(os.path.join(a.out, "images", n), quality=95)
        im.resize((W_IN, H_IN), Image.LANCZOS).save(os.path.join(tmp, n), quality=95)
        names.append(n)
    print(f"[metric] {len(names)} frames at {full_hw[1]}x{full_hw[0]}", flush=True)

    model = MapAnything.from_pretrained("facebook/map-anything-apache").to("cuda")
    print(f"[metric] MapAnything loaded ({time.time() - t0:.0f}s)", flush=True)
    views = load_images([os.path.join(tmp, n) for n in names], resize_mode="fixed_size", size=(W_IN, H_IN))
    t1 = time.time()
    with torch.no_grad():
        preds = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16",
                            apply_mask=True, mask_edges=True, apply_confidence_mask=False)
    print(f"[metric] inference on {len(names)} views: {time.time() - t1:.0f}s (scale x{float(preds[0]['metric_scaling_factor'][0]):.3f})",
          flush=True)
    shutil.rmtree(tmp, ignore_errors=True)

    H, W = full_hw
    S = np.diag([W / W_IN, H / H_IN, 1.0])
    frames, depth, conf, pts, cols = [], [], [], [], []
    rng = np.random.default_rng(0)
    for n, p in zip(names, preds):
        K = S @ p["intrinsics"][0].float().cpu().numpy()
        c2w = p["camera_poses"][0].float().cpu().numpy()          # OpenCV convention, metres
        gl = c2w.copy()
        gl[:3, 1:3] *= -1                                          # transforms.json stores OpenGL
        frames.append({"file_path": f"images/{n}", "transform_matrix": gl.tolist(),
                       "fl_x": float(K[0, 0]), "fl_y": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2])})
        d = p["depth_z"][0, ..., 0].float().cpu().numpy()
        c = p["conf"][0].float().cpu().numpy()
        m = p["mask"][0, ..., 0].cpu().numpy() > 0.5
        c = np.where(m, c, 0)
        depth.append(d.astype(np.float16))
        conf.append(c.astype(np.float16))
        P = p["pts3d"][0].float().cpu().numpy().reshape(-1, 3)
        rgb = (p["img_no_norm"][0].float().cpu().numpy().reshape(-1, 3) * 255).clip(0, 255).astype(np.uint8)
        ok = (m.reshape(-1)) & (c.reshape(-1) >= np.quantile(c[m], 0.5) if m.any() else m.reshape(-1))
        idx = np.nonzero(ok)[0]
        idx = rng.choice(idx, min(len(idx), 3000), replace=False) if len(idx) else idx
        pts.append(P[idx])
        cols.append(rgb[idx])
    meta = {"camera_model": "OPENCV", "w": W, "h": H, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
            "ply_file_path": "sparse_pc.ply", "pose_source": "mapanything", "metric": True, "frames": frames}
    json.dump(meta, open(os.path.join(a.out, "transforms.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, "depth_prior.npz"), names=np.array(names), depth=np.stack(depth),
                        conf=np.stack(conf))
    P, C = np.concatenate(pts), np.concatenate(cols)
    with open(os.path.join(a.out, "sparse_pc.ply"), "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.zeros(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"], rec["y"], rec["z"] = P.T
        rec["r"], rec["g"], rec["b"] = C.T
        f.write(rec.tobytes())
    print(f"[metric] wrote {len(names)} metric cameras, depth, {len(P):,} points in {time.time() - t0:.0f}s", flush=True)


def scale_ply_inplace(path, s):
    """Multiply x, y, z of a binary PLY's vertices by s; header and every other property kept byte for byte."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from gsio import read_ply
    v = read_ply(path)
    raw = open(path, "rb").read()
    head = raw[:raw.index(b"end_header") + len(b"end_header")]
    head += raw[len(head):len(head) + 2] if raw[len(head):len(head) + 2] == b"\r\n" else raw[len(head):len(head) + 1]
    for k in ("x", "y", "z"):
        v[k] = v[k] * s
    with open(path, "wb") as f:
        f.write(head)
        f.write(v.tobytes())


def metric_scale(processed, max_frames=40):
    """VGGT geometry is ~4x more self-consistent between frames than MapAnything's, but only up to scale. Scale it to
    metres with MapAnything: s = median over all confident pixels of all frames of (metric depth / VGGT depth)."""
    import torch
    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images
    t0 = time.time()
    tf = os.path.join(processed, "transforms.json")
    meta = json.load(open(tf))
    if meta.get("metric"):
        print("[metric] already metric", flush=True)
        return
    z = np.load(os.path.join(processed, "depth_prior.npz"))
    # the scale is a median of per-frame ratios: ~40 evenly spread frames give the same answer as all of them, ~4x faster
    pick = np.unique(np.linspace(0, len(z["names"]) - 1, min(max_frames, len(z["names"]))).astype(int))
    names = [z["names"][i] for i in pick]
    tmp = tempfile.mkdtemp()
    for n in names:
        Image.open(os.path.join(processed, "images", n)).convert("RGB").resize((W_IN, H_IN), Image.LANCZOS).save(
            os.path.join(tmp, n), quality=95)
    model = MapAnything.from_pretrained("facebook/map-anything-apache").to("cuda")
    views = load_images([os.path.join(tmp, n) for n in names], resize_mode="fixed_size", size=(W_IN, H_IN))
    with torch.no_grad():
        preds = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16",
                            apply_mask=True, mask_edges=True, apply_confidence_mask=False)
    shutil.rmtree(tmp, ignore_errors=True)
    import cv2
    ratios = []
    for i, p in enumerate(preds):
        dm = p["depth_z"][0, ..., 0].float().cpu().numpy()
        cm = p["conf"][0].float().cpu().numpy()
        dv, cv_ = z["depth"][pick[i]].astype(np.float32), z["conf"][pick[i]].astype(np.float32)
        dm = cv2.resize(dm, dv.shape[::-1], interpolation=cv2.INTER_NEAREST)
        cm = cv2.resize(cm, dv.shape[::-1], interpolation=cv2.INTER_NEAREST)
        ok = (dv > 1e-4) & (dm > 0.05) & (cv_ >= np.quantile(cv_, 0.5)) & (cm >= np.quantile(cm, 0.5))
        if ok.sum() > 500:
            ratios.append(np.median(dm[ok] / dv[ok]))
    s = float(np.median(ratios))
    spread = float(np.percentile(ratios, 90) / np.percentile(ratios, 10))
    shutil.copy(tf, os.path.join(processed, "transforms_vggt.json"))
    for fr in meta["frames"]:
        M = np.array(fr["transform_matrix"])
        M[:3, 3] *= s
        fr["transform_matrix"] = M.tolist()
    meta["metric"], meta["metric_scale"], meta["metric_scale_spread"] = True, s, spread
    meta["pose_source"] = meta.get("pose_source", "vggt") + "+mapanything-scale"
    json.dump(meta, open(tf, "w"), indent=1)
    np.savez_compressed(os.path.join(processed, "depth_prior.npz"), names=z["names"], depth=(z["depth"].astype(np.float32) * s).astype(np.float16),
                        conf=z["conf"])
    # the seed point cloud must move with the cameras and depth: left in VGGT units it sits 1/s of the way to the
    # origin, and a splat trained from it collapses (19.6k splats instead of ~97k on M7, 2026-10-15)
    ply = os.path.join(processed, meta.get("ply_file_path") or "sparse_pc.ply")
    if os.path.exists(ply):
        scale_ply_inplace(ply, s)
    print(f"[metric] VGGT scaled to metres: x{s:.4f} (per-frame agreement p90/p10 {spread:.3f}) in {time.time() - t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
