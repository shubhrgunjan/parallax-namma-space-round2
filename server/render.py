"""
render.py — server-side splat rendering, so a weak laptop/phone browser can walk a space the GPU machine renders.

The browser keeps everything cheap (controls, navigation, places, minimap) and sends its camera; this renders
the splat with gsplat on the GPU and returns a JPEG. Scenes are loaded from scene.splat (metric world frame,
the same file the browser viewer streams) and cached on the GPU.
"""

import io
import json
import math
import os
import threading
from collections import OrderedDict

import numpy as np

_lock = threading.Lock()
_cache = OrderedDict()  # path -> (mtime, tensors)
BACKGROUND = (0xDF / 255, 0xE3 / 255, 0xE8 / 255)  # matches the browser viewer
MAX_SCENES = 3


def available():
    try:
        import torch
        import gsplat  # noqa: F401
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def _load(path):
    import torch

    raw = np.fromfile(path, dtype=[("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    dev = "cuda"
    q = (raw["rot"].astype(np.float32) - 128.0) / 128.0
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-8
    return {
        "means": torch.from_numpy(raw["pos"].copy()).to(dev),
        "scales": torch.from_numpy(raw["scale"].copy()).to(dev),
        "quats": torch.from_numpy(q).to(dev),
        "colors": torch.from_numpy(raw["rgba"][:, :3].astype(np.float32) / 255.0).to(dev),
        "opacities": torch.from_numpy(raw["rgba"][:, 3].astype(np.float32) / 255.0).to(dev),
        "bg": torch.tensor([BACKGROUND], device=dev),
    }


def scene(scene_dir):
    manifest_path = os.path.join(scene_dir, "scene.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    path = os.path.join(scene_dir, manifest.get("splat", "scene.splat"))
    mtime = (os.path.getmtime(path), os.path.getmtime(manifest_path))
    with _lock:
        hit = _cache.get(path)
        if hit and hit[0] == mtime:
            _cache.move_to_end(path)
            return hit[1]
        if path.endswith(".ply"):
            import torch
            import sys
            scripts = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts")
            if scripts not in sys.path:
                sys.path.insert(0, scripts)
            from gsio import load_gaussians, SH_C0
            g = load_gaussians(path)
            dc = ((g.rgb - 0.5) / SH_C0)[:, None, :]
            rest = g.sh_rest.reshape(len(g), 3, -1).transpose(0, 2, 1) if g.sh_rest is not None else None
            colors = np.concatenate([dc, rest], axis=1) if rest is not None else dc
            t = {key: torch.tensor(value, dtype=torch.float32, device="cuda") for key, value in
                 {"means": g.means, "quats": g.quats, "scales": g.scales,
                  "opacities": g.opacity, "colors": colors, "bg": [BACKGROUND]}.items()}
            t["sh_degree"] = int(round(colors.shape[1] ** 0.5)) - 1
            M = np.asarray(manifest.get("splatTransform", np.eye(4)), dtype=np.float64)
            t["world_to_splat"] = np.linalg.inv(M)
            t["world_scale"] = float(np.cbrt(np.linalg.det(M[:3, :3])))
            t["near_plane"] = float(manifest.get("nearPlane", 0.05))
            t["rasterize_mode"] = manifest.get("rasterizeMode", "classic")
        else:
            t = _load(path)
        _cache[path] = (mtime, t)
        while len(_cache) > MAX_SCENES:
            _cache.popitem(last=False)
        return t


def render_jpeg(t, matrix_world, fov_deg, width, height, quality=82):
    """matrix_world: three.js camera.matrixWorld (column-major 16 floats, OpenGL camera axes)."""
    import torch
    from gsplat import rasterization

    width, height = max(16, min(int(width), 2560)), max(16, min(int(height), 1600))
    c2w = np.array(matrix_world, np.float64).reshape(4, 4).T
    scale = t.get("world_scale", 1.0)
    if "world_to_splat" in t:
        c2w = t["world_to_splat"] @ c2w
        c2w[:3, :3] *= scale  # remove display scale from camera orientation
    c2w = c2w @ np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL -> OpenCV camera axes
    view = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda")
    fy = 0.5 * height / math.tan(math.radians(fov_deg) / 2)
    K = torch.tensor([[fy, 0, width / 2], [0, fy, height / 2], [0, 0, 1]], dtype=torch.float32, device="cuda")
    with _lock, torch.no_grad():
        img, _, _ = rasterization(t["means"], t["quats"], t["scales"], t["opacities"], t["colors"],
                                  view[None], K[None], width, height, near_plane=t.get("near_plane", 0.05) / scale, far_plane=300.0 / scale,
                                  sh_degree=t.get("sh_degree"),
                                  backgrounds=t["bg"], packed=False,
                                  rasterize_mode=t.get("rasterize_mode", "classic"))
        rgb = (img[0].clamp(0, 1) * 255).to(torch.uint8)
        try:
            from torchvision.io import encode_jpeg
            return encode_jpeg(rgb.permute(2, 0, 1).contiguous(), quality=quality).cpu().numpy().tobytes()
        except Exception:  # noqa: BLE001 — no GPU JPEG encoder: PIL on the CPU
            from PIL import Image
            buf = io.BytesIO()
            Image.fromarray(rgb.cpu().numpy()).save(buf, format="JPEG", quality=quality)
            return buf.getvalue()
