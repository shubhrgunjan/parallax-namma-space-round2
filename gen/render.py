"""
render.py — small nvdiffrast renderer for textured meshes: look-dev turntables of generated assets and the views used
to pick the best of several generation candidates (render-and-compare).

    render_views(mesh_or_scene, n=4, size=512, elev=20)  ->  list of HxWx4 uint8 RGBA images
"""

import numpy as np
import trimesh

_CTX = {}


def _ctx():
    import nvdiffrast.torch as dr
    if "c" not in _CTX:
        _CTX["c"] = dr.RasterizeCudaContext()
    return _CTX["c"]


def _parts(obj):
    """(vertices, faces, uv or None, texture HxWx3 float or None, flat colour) per textured piece, in world coords."""
    out = []
    geoms = obj.dump() if isinstance(obj, trimesh.Scene) else [obj]
    for g in geoms:
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        uv, tex, col = None, None, np.array([0.7, 0.7, 0.7])
        vis = g.visual
        if isinstance(vis, trimesh.visual.TextureVisuals):
            mat = vis.material
            img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            if img is not None and vis.uv is not None:
                uv = np.asarray(vis.uv, np.float32)
                tex = np.asarray(img.convert("RGB"), np.float32) / 255.0
            f = getattr(mat, "baseColorFactor", None)
            if f is not None:
                col = np.asarray(f[:3], np.float64) / (255.0 if np.max(f) > 1 else 1.0)
            e = getattr(mat, "emissiveFactor", None)
            if e is not None and np.max(e) > 0.5 and tex is None:
                col = np.clip(col + np.asarray(e[:3]), 0, 1)
        elif hasattr(vis, "vertex_colors") and vis.kind == "vertex":
            col = None
        out.append((np.asarray(g.vertices, np.float32), np.asarray(g.faces, np.int32), uv, tex, col,
                    np.asarray(g.visual.vertex_colors, np.float32)[:, :3] / 255 if col is None else None))
    return out


def look_at(eye, target, up=(0, 1, 0)):
    f = target - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = r, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def perspective(fov_deg, aspect, near=0.01, far=100.0):
    t = 1 / np.tan(np.radians(fov_deg) / 2)
    return np.array([[t / aspect, 0, 0, 0], [0, t, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])


def render(obj, view, proj, size=(512, 512), light=(0.4, 0.8, 0.5), bg=(1, 1, 1)):
    """One RGBA render (uint8). view: world->camera 4x4 (OpenGL), proj: 4x4."""
    import nvdiffrast.torch as dr
    import torch
    H, W = size
    ctx = _ctx()
    dev = "cuda"
    colour = torch.tensor(bg, dtype=torch.float32, device=dev).expand(1, H, W, 3).clone()
    depth = torch.full((1, H, W), np.inf, device=dev)
    alpha = torch.zeros((1, H, W), device=dev)
    L = torch.tensor(light, dtype=torch.float32, device=dev)
    L = L / L.norm()
    VP = torch.tensor(proj @ view, dtype=torch.float32, device=dev)
    for v, f, uv, tex, col, vc in _parts(obj):
        V = torch.tensor(v, device=dev)
        F = torch.tensor(f, device=dev)
        clip = (torch.cat([V, torch.ones_like(V[:, :1])], 1) @ VP.T)[None]
        rast, _ = dr.rasterize(ctx, clip, F, (H, W))
        mask = rast[..., 3] > 0
        if not mask.any():
            continue
        if tex is not None:
            uvt = torch.tensor(uv, device=dev)
            uvi, _ = dr.interpolate(uvt[None], rast, F)
            T = torch.tensor(tex, device=dev)[None]
            uvi = torch.stack([uvi[..., 0], 1 - uvi[..., 1]], -1)
            alb = dr.texture(T.contiguous(), uvi.contiguous(), filter_mode="linear")
        elif vc is not None:
            alb, _ = dr.interpolate(torch.tensor(vc, device=dev)[None], rast, F)
        else:
            alb = torch.tensor(col, dtype=torch.float32, device=dev).expand(1, H, W, 3)
        # face normals (flat) are robust for any mesh
        fn = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1)
        fn = fn / fn.norm(dim=1, keepdim=True).clamp_min(1e-12)
        tri = (rast[..., 3].long() - 1).clamp_min(0)
        n = fn[tri]
        shade = 0.45 + 0.55 * (n @ L).abs()
        z = rast[..., 2]
        nearer = mask & (z < depth)
        c = (alb * shade[..., None]).clamp(0, 1)
        colour = torch.where(nearer[..., None], c, colour)
        depth = torch.where(nearer, z, depth)
        alpha = torch.where(nearer, torch.ones_like(alpha), alpha)
    img = torch.cat([colour, alpha[..., None]], -1)[0].flip(0)
    return (img.cpu().numpy() * 255).astype(np.uint8)


def render_views(obj, n=4, size=512, elev=20.0, az0=0.0, fov=35.0):
    """Turntable around the object's bounding box: n views, front (looking down -Z... i.e. camera at +Z) first."""
    lo, hi = (obj.bounds if not isinstance(obj, trimesh.Scene) else obj.bounds)
    c = (lo + hi) / 2
    r = np.linalg.norm(hi - lo) / 2
    dist = r / np.sin(np.radians(fov) / 2) * 1.05
    out = []
    for k in range(n):
        az = np.radians(az0 + 360.0 * k / n)
        el = np.radians(elev)
        eye = c + dist * np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
        out.append(render(obj, look_at(eye, c), perspective(fov, 1.0, dist * 0.05, dist * 4), (size, size)))
    return out


def sheet(images, cols=4):
    from PIL import Image
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    S = Image.new("RGB", (w * cols, h * rows), (255, 255, 255))
    for i, im in enumerate(images):
        S.paste(Image.fromarray(im[..., :3]), ((i % cols) * w, (i // cols) * h))
    return S
