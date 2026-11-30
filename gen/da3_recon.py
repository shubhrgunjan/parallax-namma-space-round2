#!/usr/bin/env python3
"""
da3_recon.py — camera poses + depth with Depth Anything 3 (ByteDance, DA3-LARGE-1.1: Apache-2.0).

    python gen/da3_recon.py --images work/x/frames_clean --out work/x/processed [--model depth-anything/DA3-LARGE-1.1]

DA3 is reported well ahead of VGGT on indoor pose accuracy (ScanNet++ pose AUC 85 vs 63 for the giant model) and its
large/base checkpoints are Apache-2.0. Writes the same dataset as scripts/vggt_poses.py (images/, transforms.json with
OpenGL camera-to-world, depth_prior.npz, sparse_pc.ply) so everything downstream is unchanged; metric scale is applied
afterwards (gen/metric_recon.py --scale) as for VGGT.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="depth-anything/DA3-LARGE-1.1")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--max-frames", type=int, default=400)
    a = ap.parse_args()
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "shims"))   # pycolmap stub
    import torch
    from depth_anything_3.api import DepthAnything3

    t0 = time.time()
    files = sorted(f for f in glob.glob(os.path.join(a.images, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if len(files) > a.max_frames:
        files = [files[int(i)] for i in np.linspace(0, len(files) - 1, a.max_frames)]
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    names, paths, full_hw = [], [], None
    for i, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        s = min(1.0, a.max_side / max(im.size))
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        full_hw = (im.height, im.width)
        n = f"img_{i:05d}.jpg"
        p = os.path.join(a.out, "images", n)
        im.save(p, quality=95)
        names.append(n)
        paths.append(p)
    print(f"[da3] {len(names)} frames at {full_hw[1]}x{full_hw[0]}", flush=True)
    model = DepthAnything3.from_pretrained(a.model).to(device=torch.device("cuda"))
    print(f"[da3] {a.model} loaded ({time.time() - t0:.0f}s)", flush=True)
    t1 = time.time()
    with torch.no_grad():
        pred = model.inference(paths, use_ray_pose=True, process_res=a.process_res)
    print(f"[da3] inference on {len(names)} views: {time.time() - t1:.0f}s", flush=True)
    depth = np.asarray(pred.depth, np.float32)
    conf = np.asarray(pred.conf, np.float32)
    ext = np.asarray(pred.extrinsics, np.float64)            # OpenCV world-to-camera
    ixt = np.asarray(pred.intrinsics, np.float64)
    h, w = depth.shape[1:]
    H, W = full_hw
    S = np.diag([W / w, H / h, 1.0])
    frames, pts, cols = [], [], []
    rng = np.random.default_rng(0)
    for i, n in enumerate(names):
        w2c = np.eye(4)
        w2c[:3] = ext[i]
        c2w = np.linalg.inv(w2c)
        K = S @ ixt[i]
        gl = c2w.copy()
        gl[:3, 1:3] *= -1
        frames.append({"file_path": f"images/{n}", "transform_matrix": gl.tolist(),
                       "fl_x": float(K[0, 0]), "fl_y": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2])})
        d, c = depth[i], conf[i]
        keep = c >= np.quantile(c, 0.5)
        ys, xs = np.nonzero(keep)
        sel = rng.choice(len(ys), min(len(ys), 2500), replace=False)
        ys, xs = ys[sel], xs[sel]
        z = d[ys, xs]
        Ki = ixt[i]
        cam = np.stack([(xs + 0.5 - Ki[0, 2]) / Ki[0, 0] * z, (ys + 0.5 - Ki[1, 2]) / Ki[1, 1] * z, z], 1)
        pts.append(cam @ c2w[:3, :3].T + c2w[:3, 3])
        img = np.asarray(pred.processed_images[i])
        cols.append(img[ys, xs])
    meta = {"camera_model": "OPENCV", "w": W, "h": H, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
            "ply_file_path": "sparse_pc.ply", "pose_source": "da3:" + a.model.split("/")[-1], "frames": frames}
    json.dump(meta, open(os.path.join(a.out, "transforms.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, "depth_prior.npz"), names=np.array(names), depth=depth.astype(np.float16),
                        conf=conf.astype(np.float16))
    P, C = np.concatenate(pts), np.concatenate(cols).astype(np.uint8)
    with open(os.path.join(a.out, "sparse_pc.ply"), "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.zeros(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"], rec["y"], rec["z"] = P.T
        rec["r"], rec["g"], rec["b"] = C.T
        f.write(rec.tobytes())
    print(f"[da3] wrote {len(names)} cameras + depth in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
