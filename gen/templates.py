"""Furniture built from code instead of generated: tables, desks, cabinets, shelves and bookcases are boxes and slabs,
so a template sized to the measured box is exact, takes milliseconds, and wears the object's own colours from the
video (and its own front, where the camera saw it head-on: drawer fronts, the books on a shelf). Generation (~90 s an
asset on the Thor) stays for curved things: sofas, chairs, plants.

Every function returns a trimesh in world coordinates (metres, Y up), or None when the plan lacks what it needs.
"""
import os

import numpy as np
import trimesh
from PIL import Image

ENABLED = os.environ.get("PARALLAX_TEMPLATES", "1") != "0"
TABLE = {"table", "desk", "dining table", "bench"}      # coffee and side tables are often round or designer: generated
BOX = {"cabinet", "wardrobe", "dresser", "drawer", "nightstand", "tv stand", "chest of drawers"}
SHELF = {"shelf", "bookshelf", "bookcase"}
LABELS = TABLE | BOX | SHELF


def _pbr(rgb, rough=0.55):
    from trimesh.visual.material import PBRMaterial
    c = [int(v) for v in np.clip(np.asarray(rgb, float) * 255, 0, 255)] + [255]
    return PBRMaterial(baseColorFactor=c, roughnessFactor=rough, metallicFactor=0.0)


def _part(extents, centre, rgb, rough=0.55):
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(centre)
    m.visual = trimesh.visual.TextureVisuals(material=_pbr(rgb, rough))
    return m


def _face(W, H, img, centre, rough=0.6):
    """A thin textured plate W x H in the local XY plane, facing +Z: the object's front as the video saw it."""
    import io
    m = trimesh.creation.box(extents=[W, H, 0.004])
    uv = np.c_[m.vertices[:, 0] / W + 0.5, m.vertices[:, 1] / H + 0.5]
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    buf.seek(0)
    from trimesh.visual.material import PBRMaterial
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=PBRMaterial(baseColorTexture=Image.open(buf),
                                                                         roughnessFactor=rough, metallicFactor=0.0))
    m.apply_translation(centre)
    return m


def top_patch(crop):
    """The biggest clean square of the object's upper half in the video crop (a table top's own wood, laminate or
    paint), for tiling over the top. None when the top shows too little."""
    import cv2
    a = np.asarray(crop)
    m = (a[..., 3] > 127).astype(np.uint8)
    ys = np.nonzero(m.any(1))[0]
    if len(ys) < 20:
        return None
    m[ys.min() + (ys.max() - ys.min()) // 2:] = 0          # the upper half: the top, not the legs or what's under it
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    r = float(dist.max())
    if r < 12:
        return None
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    h = int(r * 0.7)
    patch = a[y - h:y + h, x - h:x + h, :3]
    return Image.fromarray(np.ascontiguousarray(patch)).resize((256, 256), Image.LANCZOS)


def _tiled_top(W, D, t, img, centre, tile_m=0.4, rough=0.45):
    """A slab whose top shows img, tiled every tile_m metres (mirrored so the tiles meet without seams)."""
    import io
    a = np.asarray(img.convert("RGB"))
    seamless = np.vstack([np.hstack([a, a[:, ::-1]]), np.hstack([a[::-1], a[::-1, ::-1]])])
    m = trimesh.creation.box(extents=[W, t, D])
    uv = np.c_[m.vertices[:, 0] / (2 * tile_m), m.vertices[:, 2] / (2 * tile_m)]
    buf = io.BytesIO()
    Image.fromarray(seamless).save(buf, format="JPEG", quality=90)
    buf.seek(0)
    from trimesh.visual.material import PBRMaterial
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=PBRMaterial(baseColorTexture=Image.open(buf),
                                                                         roughnessFactor=rough, metallicFactor=0.0))
    m.apply_translation(centre)
    return m


def frame(o, cam_xz=None):
    """Local axes of the object's box: x along its long side, z to its front (the side the camera saw), y up.
    Returns (M 4x4 local->world, W, D) with the origin at the footprint centre on its bottom."""
    from shapely.geometry import MultiPoint
    fp = np.array(o.get("footprint") or [])
    if len(fp) >= 3:
        rect = np.array(MultiPoint([tuple(p) for p in fp]).minimum_rotated_rectangle.exterior.coords)[:4]
        e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
        long_, short = (e1, e2) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, e1)
        W, D, c = float(np.linalg.norm(long_)), float(np.linalg.norm(short)), rect.mean(0)
        x = long_ / max(W, 1e-9)
    else:
        ca, sa = np.cos(o["yaw"]), np.sin(o["yaw"])
        x, W, D, c = np.array([ca, sa]), float(o["size"][0]), float(o["size"][2]), np.array(o["center"])[[0, 2]]
    # the measured box, not the point hull, decides size when the hull is clipped (partly seen)
    W, D = max(W, 0.25 * float(o["size"][0]), 0.1), max(D, 0.25 * float(o["size"][2]), 0.08)
    n = np.array([-x[1], x[0]])
    if cam_xz is not None and np.dot(np.asarray(cam_xz) - c, n) < 0:
        n, x = -n, -x
    bottom = float(o["center"][1] - o["size"][1] / 2)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = [x[0], 0, x[1]], [0, 1, 0], [n[0], 0, n[1]]
    M[:3, 3] = [c[0], bottom, c[1]]
    return M, W, D


def _colours(crop):
    """Median colours of the object's upper fifth (a table top, a cabinet top) and lower half (legs, plinth)."""
    a = np.asarray(crop)
    m = a[..., 3] > 127
    ys = np.nonzero(m.any(1))[0]
    if len(ys) < 10:
        return None, None, None
    y0, y1 = ys.min(), ys.max()
    rows = lambda f0, f1: m & (np.arange(a.shape[0])[:, None] >= y0 + f0 * (y1 - y0)) & \
        (np.arange(a.shape[0])[:, None] <= y0 + f1 * (y1 - y0))   # noqa: E731
    med = lambda sel: np.median(a[..., :3][sel], 0) / 255 if sel.sum() > 30 else None   # noqa: E731
    return med(rows(0, 0.2)), med(rows(0.5, 1.0)), med(m)


def _front(crop):
    """The object's pixels, cropped to its silhouette: the front face's texture."""
    a = np.asarray(crop)
    ys, xs = np.nonzero(a[..., 3] > 127)
    if len(ys) < 200:
        return None
    rgb = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1, :3].copy()
    return Image.fromarray(rgb)


def frontal(o, M, cam_xz, max_deg=35):
    """The best view looks at the object's front within max_deg: its crop can be the front face."""
    if cam_xz is None:
        return False
    v = np.asarray(cam_xz) - M[[0, 2], 3]
    n = M[[0, 2], 2]
    cos = float(np.dot(v, n) / max(np.linalg.norm(v), 1e-9))
    return cos > np.cos(np.radians(max_deg))


def table(o, crop, cam_xz=None):
    M, W, D = frame(o, cam_xz)
    H = float(np.clip(o["size"][1], 0.25, 1.2))
    top_c, leg_c, all_c = _colours(crop) if crop is not None else (None, None, None)
    top_c = top_c if top_c is not None else (all_c if all_c is not None else [0.6, 0.45, 0.3])
    leg_c = leg_c if leg_c is not None else np.asarray(top_c) * 0.8
    t = float(np.clip(0.035 * H / 0.75, 0.025, 0.05))
    parts = []
    from shapely.geometry import MultiPoint
    fp = np.array(o.get("footprint") or [])
    hull = MultiPoint([tuple(p) for p in fp]).convex_hull if len(fp) >= 3 else None
    round_ = hull is not None and hull.area / max(W * D, 1e-6) < 0.83 and min(W, D) / max(W, D) > 0.8
    if round_:                                   # a round top on a pedestal (trimesh cylinders run along Z: stand them up)
        up = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
        r = (W + D) / 4
        top = trimesh.creation.cylinder(radius=r, height=t, sections=48, transform=up)
        top.apply_translation([0, H - t / 2, 0])
        top.visual = trimesh.visual.TextureVisuals(material=_pbr(top_c, 0.45))
        ped = trimesh.creation.cylinder(radius=max(0.03, 0.07 * r), height=H - t, sections=24, transform=up)
        ped.apply_translation([0, (H - t) / 2, 0])
        ped.visual = trimesh.visual.TextureVisuals(material=_pbr(leg_c, 0.5))
        foot = trimesh.creation.cylinder(radius=0.45 * r, height=0.02, sections=36, transform=up)
        foot.apply_translation([0, 0.01, 0])
        foot.visual = trimesh.visual.TextureVisuals(material=_pbr(leg_c, 0.5))
        parts = [top, ped, foot]
    else:                                        # a rectangular top on four legs, set in from the edges
        patch = top_patch(crop) if crop is not None else None
        if patch is not None:                    # most tables are one material: legs in the top's colour
            leg_c = np.median(np.asarray(patch).reshape(-1, 3), 0) / 255 * 0.92
        parts.append(_tiled_top(W, D, t, patch, [0, H - t / 2, 0]) if patch is not None
                     else _part([W, t, D], [0, H - t / 2, 0], top_c, 0.45))
        lw, ins = float(np.clip(0.045 * max(W, D) / 1.2, 0.035, 0.06)), 0.04
        for sx in (-1, 1):
            for sz in (-1, 1):
                parts.append(_part([lw, H - t, lw], [sx * (W / 2 - ins - lw / 2), (H - t) / 2, sz * (D / 2 - ins - lw / 2)],
                                   leg_c, 0.5))
        if o["label"] == "desk" and H > 0.6:    # a desk's modesty panel at the back
            parts.append(_part([W - 2 * ins, 0.35 * H, 0.015], [0, H - t - 0.175 * H, -(D / 2 - ins)], leg_c, 0.5))
    m = trimesh.util.concatenate(parts)
    m.apply_transform(M)
    return m


def box(o, crop, cam_xz=None):
    M, W, D = frame(o, cam_xz)
    H = float(max(o["size"][1], 0.15))
    _, _, all_c = _colours(crop) if crop is not None else (None, None, None)
    body = all_c if all_c is not None else [0.85, 0.85, 0.83]
    plinth = 0.06 if (o["center"][1] - o["size"][1] / 2) < 0.1 and H > 0.4 else 0.0
    parts = []
    if plinth:
        parts.append(_part([W - 0.04, plinth, D - 0.05], [0, plinth / 2, -0.025], np.asarray(body) * 0.5, 0.6))
    parts.append(_part([W, H - plinth, D], [0, plinth + (H - plinth) / 2, 0], body, 0.45))
    front = _front(crop) if crop is not None and frontal(o, M, cam_xz) else None
    if front is not None:                        # drawer and door fronts as the camera saw them
        parts.append(_face(W - 0.01, H - plinth - 0.01, front, [0, plinth + (H - plinth) / 2, D / 2 + 0.003]))
    m = trimesh.util.concatenate(parts)
    m.apply_transform(M)
    return m


def shelf(o, crop, cam_xz=None):
    M, W, D = frame(o, cam_xz)
    H = float(max(o["size"][1], 0.03))
    _, _, all_c = _colours(crop) if crop is not None else (None, None, None)
    body = all_c if all_c is not None else [0.9, 0.88, 0.84]
    if H < 0.3:                                  # a wall ledge: one slab
        m = _part([W, max(0.025, min(H, 0.04)), max(D, 0.15)], [0, H / 2, 0], body, 0.5)
        m.apply_transform(M)
        return m
    t, D = 0.02, float(np.clip(D, 0.2, 0.5))
    n = max(1, int(round(H / 0.35)))
    if o["center"][1] - o["size"][1] / 2 > 0.3:  # wall-mounted open shelving: the boards only, no carcass
        m = trimesh.util.concatenate([_part([W, t, D], [0, min(H - t / 2, t / 2 + k * (H - t) / n), 0], body, 0.5)
                                      for k in range(n + 1)])
        m.apply_transform(M)
        return m
    parts = [_part([t, H, D], [sx * (W / 2 - t / 2), H / 2, 0], body, 0.5) for sx in (-1, 1)]
    parts.append(_part([W, H, 0.01], [0, H / 2, -D / 2 + 0.005], np.asarray(body) * 0.92, 0.6))     # back
    for k in range(n + 1):                       # bottom, shelves, top
        y = min(H - t / 2, t / 2 + k * (H - t) / n)
        parts.append(_part([W - 2 * t, t, D - 0.01], [0, y, 0.005], body, 0.5))
    front = _front(crop) if crop is not None and frontal(o, M, cam_xz, max_deg=40) else None
    if front is not None:                        # the books and things on it, as the camera saw them, just inside
        parts.append(_face(W - 2 * t, H - t, front, [0, H / 2, D / 2 - 0.03], rough=0.7))
    m = trimesh.util.concatenate(parts)
    m.apply_transform(M)
    return m


def is_round(o):
    from shapely.geometry import MultiPoint
    fp = np.array(o.get("footprint") or [])
    if len(fp) < 3:
        return False
    hull = MultiPoint([tuple(p) for p in fp]).convex_hull
    rect = hull.minimum_rotated_rectangle
    e = np.array(rect.exterior.coords)
    W, D = np.linalg.norm(e[1] - e[0]), np.linalg.norm(e[2] - e[1])
    return hull.area / max(rect.area, 1e-6) < 0.83 and min(W, D) / max(W, D, 1e-6) > 0.8


def choose(o, crop, cam_xz=None):
    """A template where it is as good as a generated asset or better, else None (generate it):
    bookcases and shelves always (their front shows what is on them), rectangular tables and desks always (a top on
    legs at the exact size), cabinets only when the camera saw their front head-on (a plain box from an angle looks
    cheaper than a generated one). Round tables and everything curved are generated."""
    if not ENABLED or crop is None:
        return None
    if o["label"] in SHELF:
        return shelf(o, crop, cam_xz)
    if o["label"] in TABLE and not is_round(o):
        return table(o, crop, cam_xz)
    if o["label"] in BOX:
        M, _, _ = frame(o, cam_xz)
        return box(o, crop, cam_xz) if frontal(o, M, cam_xz) and _front(crop) is not None else None
    return None


def build(o, crop, cam_xz=None):
    """The template mesh for an object, or None if its label has none."""
    if o["label"] in TABLE:
        return table(o, crop, cam_xz)
    if o["label"] in BOX:
        return box(o, crop, cam_xz)
    if o["label"] in SHELF:
        return shelf(o, crop, cam_xz)
    return None
