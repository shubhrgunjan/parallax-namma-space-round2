"""
fit.py — place a generated asset exactly where the video says it is, and measure how well it agrees.

The plan (gen/layout.py) gives each object a metric box: centre, footprint rectangle (yaw), height, support. A
generated asset (canonical: Y up, front +Z) is first stretched into that box for each of the four ways it could face
(the box knows its footprint, not which side is the front), then the pose is refined by rendering the asset's
silhouette into the real video frames (metric cameras) and matching the tracked masks:

    score = mean over frames of  |S ∩ M| / |(S ∪ M) \\ O|

S = rendered silhouette, M = the object's mask, O = pixels of *other* objects that may hide this one (don't care).
Search: 4 facings × yaw ±12° (1°, then 0.25°) × x/z ±8 cm × per-axis scale ±10%. The plan stays the authority: the
asset can't wander off its box. Returns the 4×4 canonical→world transform and the agreement (IoU) to report.
"""

import numpy as np
import trimesh

_CTX = {}


def _ctx():
    import nvdiffrast.torch as dr
    if "c" not in _CTX:
        _CTX["c"] = dr.RasterizeCudaContext()
    return _CTX["c"]


class Views:
    """The object's frames: cameras in the plan's world frame, its masks and the other objects' masks, at low res."""

    def __init__(self, frames, T, masks, others, size=(112, 200), max_views=10, depth=None, depth_weight=0.35):
        import torch
        self.torch = torch
        H, W = size
        names = [n for n in masks if n in frames][:max_views]
        self.names = names
        Tinv = np.linalg.inv(T)
        mats, M, O, W2C, D = [], [], [], [], []
        for n in names:
            fr = frames[n]
            K = fr["K"]
            w2c = np.linalg.inv(fr["c2w"]) @ Tinv                 # world (plan) -> camera (OpenCV)
            iw, ih = 2 * K[0, 2], 2 * K[1, 2]
            near, far = 0.05, 50.0
            # OpenCV pinhole -> OpenGL clip (y down in image, so flip y)
            P = np.array([[2 * K[0, 0] / iw, 0, 1 - 2 * K[0, 2] / iw, 0],
                          [0, -2 * K[1, 1] / ih, 2 * K[1, 2] / ih - 1, 0],
                          [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
                          [0, 0, -1, 0]])
            flip = np.diag([1, -1, -1, 1.0])                         # OpenCV camera -> OpenGL camera
            mats.append(P @ flip @ w2c)
            W2C.append(w2c)
            if depth is not None and n in depth:            # measured depth (raw units, like the cameras)
                from PIL import Image as _I
                D.append(np.asarray(_I.fromarray(depth[n][0].astype(np.float32)).resize((W, H), _I.NEAREST)))
            else:
                D.append(np.zeros((H, W), np.float32))
            M.append(_resize(masks[n], (H, W)))
            O.append(_resize(others.get(n, np.zeros_like(masks[n])), (H, W)) & ~M[-1])
        self.mvp = torch.tensor(np.array(mats), dtype=torch.float32, device="cuda")
        self.cams = np.array([(T @ np.r_[frames[n]["c2w"][:3, 3], 1.0])[:3] for n in names]) if names else None
        self.M = torch.tensor(np.array(M), device="cuda")
        self.w2c = torch.tensor(np.array(W2C), dtype=torch.float32, device="cuda") if names else None
        self.D = torch.tensor(np.array(D), dtype=torch.float32, device="cuda") if names else None
        self.depth_weight = depth_weight if depth is not None else 0.0
        self.O = torch.tensor(np.array(O), device="cuda")
        self.size = size

    def silhouettes(self, V, F, with_depth=False):
        import nvdiffrast.torch as dr
        torch = self.torch
        Vh = torch.cat([V, torch.ones_like(V[:, :1])], 1)
        clip = torch.einsum("vk,nmk->nvm", Vh, self.mvp).contiguous()
        rast, _ = dr.rasterize(_ctx(), clip, F, self.size)
        S = rast[..., 3] > 0
        if not with_depth:
            return S
        z = torch.einsum("vk,nmk->nvm", Vh, self.w2c)[..., 2:3].contiguous()      # camera-space depth per vertex
        Z, _ = dr.interpolate(z, rast, F)
        return S, Z[..., 0]

    def score(self, V, F):
        use_d = self.depth_weight > 0
        out = self.silhouettes(V, F, with_depth=use_d)
        S, Z = out if use_d else (out, None)
        inter = (S & self.M).sum((1, 2)).float()
        union = ((S | self.M) & ~(self.O & S & ~self.M)).sum((1, 2)).float()
        w = self.M.sum((1, 2)).float()
        iou = inter / union.clamp_min(1)
        total = float((iou * w).sum() / w.sum().clamp_min(1))
        if use_d:
            # depth agreement: inside the object's mask where the asset covers it, its surface must sit where the
            # camera measured it (within 4%) — silhouettes alone can't tell front from back or near from far
            ok = S & self.M & (self.D > 0)
            rel = (Z - self.D).abs() / self.D.clamp_min(1e-3)
            good = ((rel < 0.04) & ok).sum((1, 2)).float()
            frac = good / ok.sum((1, 2)).float().clamp_min(1)
            total += self.depth_weight * float((frac * w).sum() / w.sum().clamp_min(1))
        return total, iou.cpu().numpy()


def _resize(m, size):
    from PIL import Image
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(size[::-1], Image.BILINEAR)) > 100


def box_transform(ext, centre_lo, plan, facing, dyaw=0.0, dxz=(0.0, 0.0), dscale=(1.0, 1.0, 1.0), bottom=None):
    """Canonical asset (extents ext, bbox min corner centre_lo) -> world, stretched into the plan box facing
    plan_yaw + facing*90° (+ dyaw)."""
    w, h, d = plan["size"]
    if facing % 2 == 1:
        w, d = d, w                                   # turned 90°: the asset's width runs along the box's depth
    S = np.diag([w / ext[0] * dscale[0], h / ext[1] * dscale[1], d / ext[2] * dscale[2], 1.0])
    C = np.eye(4)
    C[:3, 3] = -centre_lo
    yaw = -(plan["yaw"]) + facing * np.pi / 2 + dyaw   # layout yaw is the long axis angle in x/z (atan2(z, x))
    R = trimesh.transformations.rotation_matrix(yaw, [0, 1, 0])
    Tt = np.eye(4)
    by = plan["center"][1] - plan["size"][1] / 2 if bottom is None else bottom
    Tt[:3, 3] = [plan["center"][0] + dxz[0], by + h * dscale[1] / 2, plan["center"][2] + dxz[1]]
    return Tt @ R @ S @ C, yaw


def register(mesh, plan, views, bottom=None, coarse_only=False, free_yaw=False, locked=False, front_weight=0.08):
    """-> (4x4, agreement, info). mesh: canonical asset; plan: layout object; views: Views."""
    import torch
    proxy = mesh
    if len(mesh.faces) > 6000:
        try:
            import fast_simplification
            v, f = fast_simplification.simplify(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32),
                                                1 - 6000 / len(mesh.faces))
            proxy = trimesh.Trimesh(v, f, process=False)
        except Exception:  # noqa: BLE001
            pass
    lo, hi = mesh.bounds
    ext = np.maximum(hi - lo, 1e-6)
    centre = (lo + hi) / 2
    V0 = torch.tensor(np.asarray(proxy.vertices), dtype=torch.float32, device="cuda")
    F = torch.tensor(np.asarray(proxy.faces), dtype=torch.int32, device="cuda")

    def evaluate(M):
        Mt = torch.tensor(M, dtype=torch.float32, device="cuda")
        V = V0 @ Mt[:3, :3].T + Mt[:3, 3]
        s, per = views.score(V, F)
        if views.cams is not None and front_weight:
            # silhouettes can't tell front from back; the cameras can: people film the front of things
            f = M[:3, :3] @ np.array([0, 0, 1.0])
            f = f[[0, 2]] / max(np.linalg.norm(f[[0, 2]]), 1e-9)
            c = M[:3, 3][[0, 2]]
            d = views.cams[:, [0, 2]] - c
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            s = s + front_weight * float(np.mean(d @ f))
        return s, per

    best = (-1.0, None)
    facings = [int(plan["facing"])] if plan.get("facing") is not None else range(4)
    if views is None:                                 # no video evidence (an object added by hand): the plan, exactly
        M, yaw = box_transform(ext, centre, plan, facings[0], bottom=bottom)
        return M, None, {"facing": int(facings[0]), "yaw": float(yaw), "dyaw_deg": 0.0, "dxz_m": [0, 0],
                         "dscale": [1, 1, 1], "per_view_iou": []}
    if locked:
        coarse_only, free_yaw = True, False           # edited by hand: the video may only choose which way it faces
    for facing in facings:
        for dyaw in (np.zeros(1) if locked else np.radians(np.arange(-45, 46, 5) if free_yaw else np.arange(-12, 13, 3))):
            M, yaw = box_transform(ext, centre, plan, facing, dyaw, bottom=bottom)
            s, _ = evaluate(M)
            if s > best[0]:
                best = (s, (facing, dyaw, (0.0, 0.0), (1.0, 1.0, 1.0)))
    if not coarse_only:
        facing, dyaw, dxz, dsc = best[1]
        for step_y, step_t, step_s in ((np.radians(1.0), 0.03, 0.04), (np.radians(0.25), 0.01, 0.015)):
            improved = True
            while improved:
                improved = False
                cands = [(dyaw + step_y, dxz, dsc), (dyaw - step_y, dxz, dsc),
                         (dyaw, (dxz[0] + step_t, dxz[1]), dsc), (dyaw, (dxz[0] - step_t, dxz[1]), dsc),
                         (dyaw, (dxz[0], dxz[1] + step_t), dsc), (dyaw, (dxz[0], dxz[1] - step_t), dsc)]
                for k in range(3):
                    for sg in (1, -1):
                        d2 = list(dsc)
                        d2[k] *= 1 + sg * step_s
                        cands.append((dyaw, dxz, tuple(d2)))
                for dy, dt, ds in cands:
                    if abs(np.degrees(dy)) > (50 if free_yaw else 15) or abs(dt[0]) > 0.08 or abs(dt[1]) > 0.08 or \
                            any(abs(x - 1) > 0.1 for x in ds):
                        continue                       # the plan is the authority: stay inside its tolerance
                    M, _ = box_transform(ext, centre, plan, facing, dy, dt, ds, bottom=bottom)
                    s, _ = evaluate(M)
                    if s > best[0] + 1e-4:
                        best = (s, (facing, dy, dt, ds))
                        dyaw, dxz, dsc = dy, dt, ds
                        improved = True
    facing, dyaw, dxz, dsc = best[1]
    M, yaw = box_transform(ext, centre, plan, facing, dyaw, dxz, dsc, bottom=bottom)
    s, per = evaluate(M) if views is not None else (None, [])
    if views is not None:                     # report plain silhouette agreement (comparable across versions)
        w = views.M.sum((1, 2)).float().cpu().numpy()
        s = float((per * w).sum() / max(w.sum(), 1))
    return M, s, {"facing": int(facing), "yaw": float(yaw), "dyaw_deg": round(float(np.degrees(dyaw)), 2),
                  "dxz_m": [round(float(x), 3) for x in dxz], "dscale": [round(float(x), 3) for x in dsc],
                  "per_view_iou": [round(float(x), 3) for x in per]}
