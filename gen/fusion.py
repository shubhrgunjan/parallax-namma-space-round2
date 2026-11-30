"""
fusion.py — object shapes from the video itself, with the generator only completing what no camera saw.

A single-image generator has to guess an object's shape; the video saw the object from 5-40 frames. For each
object a voxel grid is filled from three kinds of evidence:
  * surface   — in every frame where the object was segmented, voxels near the depth the camera measured at that
                pixel (a truncated signed distance, averaged over frames) — the real front/sides of the object
  * free      — voxels clearly in front of what any frame saw are empty, whoever's pixel it was
  * unseen    — everything else: here (and only here) the fitted generated mesh, or the measured box, fills in
Occupied = observed inside of the surface  +  (completion ∩ not free). The result is closed, smoothed and meshed, so
textures baked from the photos land on geometry that matches the real object.
"""

import numpy as np
import trimesh

import geometry as G


def _inside(mesh, pts, pitch):
    """Occupancy of a (closed-ish) mesh at query points, via a filled voxelisation."""
    from scipy import ndimage
    vox = mesh.voxelized(pitch)
    grid = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(vox.matrix, 2), iterations=1))
    idx = np.round((pts - vox.transform[:3, 3]) / pitch).astype(int) + 2
    ok = np.all((idx >= 0) & (idx < grid.shape), axis=1)
    out = np.zeros(len(pts), bool)
    out[ok] = grid[tuple(idx[ok].T)]
    return out


def fuse(obj, completion, frames, depth, masks, T, mpu, voxel=0.02, trunc=0.05, max_dim=150):
    """completion: fitted generated mesh or box in world metric coords. masks: {frame: bool (half processed res)}.
    Returns (mesh, stats) or (None, stats) when the video saw too little of the object."""
    from scipy import ndimage
    from skimage import measure
    lo = completion.bounds[0] - 0.05
    hi = completion.bounds[1] + 0.05
    lo[1] = max(lo[1], -0.02)                      # nothing below the floor
    voxel = max(voxel, float((hi - lo).max()) / max_dim)
    dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    gx, gy, gz = [lo[i] + voxel * np.arange(dims[i]) for i in range(3)]
    Pw = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
    raw = G.apply(np.linalg.inv(T), Pw)
    tsdf = np.zeros(len(Pw), np.float32)
    wsum = np.zeros(len(Pw), np.float32)
    free = np.zeros(len(Pw), np.int16)
    seen_frames = 0
    byname = {f["name"]: f for f in frames}
    for name, m in masks.items():
        # depth smears across object outlines: only the mask's interior counts as evidence of the object's surface
        m = ndimage.binary_erosion(m, iterations=3)
        fr = byname.get(name)
        if fr is None or name not in depth:
            continue
        d, c = depth[name]
        w2c = np.linalg.inv(fr["c2w"])
        pc = raw @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        W0, H0 = 2 * fr["K"][0, 2], 2 * fr["K"][1, 2]
        u = fr["K"][0, 0] * pc[:, 0] / np.maximum(z, 1e-6) + fr["K"][0, 2]
        v = fr["K"][1, 1] * pc[:, 1] / np.maximum(z, 1e-6) + fr["K"][1, 2]
        ok = (z > 1e-3) & (u >= 0) & (u < W0) & (v >= 0) & (v < H0)
        if not ok.any():
            continue
        seen_frames += 1
        dh, dw = d.shape
        iu = np.clip((u * dw / W0).astype(int), 0, dw - 1)
        iv = np.clip((v * dh / H0).astype(int), 0, dh - 1)
        good = ok & (c[iv, iu] >= np.quantile(c, 0.3))
        sdf = (d[iv, iu] - z) * mpu                 # metres, positive = in front of the observed surface
        mh, mw = m.shape
        mu = np.clip((u * mw / W0).astype(int), 0, mw - 1)
        mv = np.clip((v * mh / H0).astype(int), 0, mh - 1)
        inmask = m[mv, mu]
        free += (good & (sdf > trunc)).astype(np.int16)
        band = good & inmask & (np.abs(sdf) < trunc)
        tsdf[band] += np.clip(sdf[band] / trunc, -1, 1)
        wsum[band] += 1
    stats = {"frames": seen_frames}
    if seen_frames < 2 or (wsum > 0).sum() < 50:
        return None, stats
    observed_in = (wsum >= 2) & (tsdf / np.maximum(wsum, 1) < 0)   # two views must agree
    comp = _inside(completion, Pw, voxel)
    is_free = free >= 2                              # two frames saw through it: really empty
    occ = (observed_in | (comp & ~is_free)).reshape(tuple(dims))
    occ = ndimage.binary_closing(occ, iterations=2)
    occ = ndimage.binary_fill_holes(occ)
    occ = ndimage.binary_opening(occ, iterations=2)                 # no thin spurs or floating chips
    lab, n = ndimage.label(occ)
    if n == 0:
        return None, stats
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    occ = lab == sizes.argmax()                      # one solid body
    stats.update(observed=float(observed_in.sum()) / max(occ.sum(), 1), voxels=int(occ.sum()), voxel_m=round(voxel, 4))
    if occ.sum() < 30:
        return None, stats
    vv, ff, _, _ = measure.marching_cubes(np.pad(occ, 1).astype(np.float32), 0.5)
    vv = (vv - 1) * voxel + lo
    mesh = trimesh.Trimesh(vv, ff[:, ::-1], process=True)
    trimesh.smoothing.filter_taubin(mesh, iterations=10)
    return mesh, stats
