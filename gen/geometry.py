"""
geometry.py — shared scene geometry for the compositional pipeline: cameras, gravity, floor, metric scale, room footprint.

Everything downstream (objects, shell, physics, viewer) lives in one metric world frame:
    +Y up, floor at y = 0, metres, X/Z aligned with the dominant walls.
"""

import json
import os

import numpy as np


def load_dataset(processed):
    """Frames, intrinsics and OpenCV camera-to-world poses from a VGGT/nerfstudio transforms.json."""
    with open(os.path.join(processed, "transforms.json")) as f:
        meta = json.load(f)
    frames = sorted(meta["frames"], key=lambda fr: fr["file_path"])
    out = []
    for fr in frames:
        c2w = np.array(fr["transform_matrix"], np.float64)
        c2w[:3, 1:3] *= -1  # OpenGL -> OpenCV
        g = lambda k: fr.get(k, meta.get(k))  # noqa: E731
        K = np.array([[g("fl_x"), 0, g("cx")], [0, g("fl_y"), g("cy")], [0, 0, 1]], np.float64)
        out.append({"name": os.path.basename(fr["file_path"]), "path": os.path.join(processed, fr["file_path"]),
                    "K": K, "c2w": c2w})
    return meta, out


def load_depth(processed):
    p = os.path.join(processed, "depth_prior.npz")
    z = np.load(p)
    return {n: (z["depth"][i].astype(np.float32), z["conf"][i].astype(np.float32))
            for i, n in enumerate(z["names"].tolist())}


def unproject(depth, conf, K, c2w, img_hw, mask=None, conf_q=0.35, max_pts=None, rng=None):
    """Lift (masked) depth-prior pixels to world points. depth/conf are at VGGT resolution; K is for img_hw."""
    h, w = depth.shape
    H, W = img_hw
    sy, sx = h / H, w / W
    keep = conf >= np.quantile(conf, conf_q)
    if mask is not None:
        m = mask
        if m.shape != (h, w):  # nearest-resize the mask to the depth grid
            yi = np.clip((np.arange(h) / sy).astype(int), 0, H - 1)
            xi = np.clip((np.arange(w) / sx).astype(int), 0, W - 1)
            m = m[yi][:, xi]
        keep &= m
    ys, xs = np.nonzero(keep)
    if max_pts and len(ys) > max_pts:
        sel = (rng or np.random.default_rng(0)).choice(len(ys), max_pts, replace=False)
        ys, xs = ys[sel], xs[sel]
    z = depth[ys, xs]
    u, v = (xs + 0.5) / sx, (ys + 0.5) / sy  # pixel centres in image coordinates
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
    return cam @ c2w[:3, :3].T + c2w[:3, 3]


def world_frame(frames, points, capture_height=1.4, metric=False):
    """Gravity, floor and metric scale -> 4x4 transform (raw VGGT units -> metric, Y up, floor y=0).

    Up = mean camera up. Floor = the lowest substantial horizontal layer of points (furniture tops form a denser
    layer above a plain floor). Scale = capture height / median camera height above that floor."""
    ups = np.array([-f["c2w"][:3, 1] for f in frames])  # OpenCV camera: -Y is up
    up = ups.mean(0)
    up /= np.linalg.norm(up)
    cams = np.array([f["c2w"][:3, 3] for f in frames])
    h = points @ up
    below = points[h < np.median(cams @ up)]
    hb = below @ up
    extent = np.percentile(h, 98) - np.percentile(h, 2)
    bw = extent / 80
    hist, edges = np.histogram(hb, bins=np.arange(hb.min(), hb.max() + bw, bw))
    sm = np.convolve(hist, np.ones(3) / 3, mode="same")
    peaks = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] >= 0.3 * sm.max()]
    lvl = (edges[peaks[0]] + edges[peaks[0] + 1]) / 2 if peaks else np.percentile(hb, 2)
    band = below[np.abs(hb - lvl) < 3 * bw]
    # refine the floor normal on the band (least squares plane, constrained near gravity)
    n = up
    if len(band) > 100:
        c = band.mean(0)
        _, _, vt = np.linalg.svd(band - c, full_matrices=False)
        cand = vt[2] * np.sign(vt[2] @ up)
        if np.degrees(np.arccos(np.clip(cand @ up, -1, 1))) < 12:
            n = cand
        lvl = float(band.mean(0) @ n)
    cam_h = np.median(cams @ n - lvl)
    s = 1.0 if metric else capture_height / cam_h   # metric reconstructions (MapAnything) need no guessed scale
    R = _rot_to_y(n)
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = -s * R @ (n * lvl)
    # yaw: dominant wall direction of mid-height points
    W = apply(T, points)
    mid = W[(W[:, 1] > 0.3) & (W[:, 1] < 2.0)]
    theta = dominant_angle(mid[:, [0, 2]]) if len(mid) > 200 else 0.0
    c_, s_ = np.cos(theta), np.sin(theta)
    Ry = np.array([[c_, 0, -s_, 0], [0, 1, 0, 0], [s_, 0, c_, 0], [0, 0, 0, 1]])  # same rotation dominant_angle scored
    return Ry @ T, {"metresPerUnit": float(s), "cameraHeightUnits": float(cam_h), "wallYawDeg": float(np.degrees(theta))}


def apply(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


def _rot_to_y(n):
    y = np.array([0, 1.0, 0])
    v = np.cross(n, y)
    c = float(n @ y)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def dominant_angle(xz, res=0.05):
    """Angle (rad, in [-pi/4, pi/4)) that best aligns wall points with the X/Z axes (histogram sharpness)."""
    best, best_t = -1, 0.0
    sub = xz[np.random.default_rng(0).choice(len(xz), min(len(xz), 40000), replace=False)]
    for t in np.radians(np.arange(-45, 45, 1.0)):
        c, s = np.cos(t), np.sin(t)
        r = sub @ np.array([[c, -s], [s, c]]).T  # (x, z) rotated by t
        score = 0
        for k in range(2):
            hst, _ = np.histogram(r[:, k], bins=max(10, int(np.ptp(r[:, k]) / res)))
            score += (hst.astype(float) ** 2).sum()
        if score > best:
            best, best_t = score, t
    return best_t


def oriented_box(P):
    """Gravity-aligned box of metric points: centre, size (x, y, z) and yaw about +Y."""
    lo_y, hi_y = np.percentile(P[:, 1], [2, 98])
    xz = P[:, [0, 2]]
    c = np.median(xz, 0)
    cov = np.cov((xz - c).T) if len(xz) > 3 else np.eye(2)
    w, v = np.linalg.eigh(cov)
    ax = v[:, 1]
    yaw = float(np.arctan2(ax[1], ax[0]))
    ca, sa = np.cos(yaw), np.sin(yaw)
    local = (xz - c) @ np.array([[ca, sa], [-sa, ca]]).T
    lo, hi = np.percentile(local, 2, 0), np.percentile(local, 98, 0)
    mid = (lo + hi) / 2
    centre_xz = c + mid @ np.array([[ca, sa], [-sa, ca]])
    return {"center": [float(centre_xz[0]), float((lo_y + hi_y) / 2), float(centre_xz[1])],
            "size": [float(hi[0] - lo[0]), float(hi_y - lo_y), float(hi[1] - lo[1])], "yaw": yaw}
