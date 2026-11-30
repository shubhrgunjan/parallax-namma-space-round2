#!/usr/bin/env python3
"""
polish.py — Stage B, "polished" build: a clean, catalogue-quality scene from the scene graph. Faithfulness to every
detail of the capture is traded for clean geometry and clean materials (the NVIDIA GATOR look).

    python gen/polish.py --processed work/x/processed --understand work/x/understand --out work/x/composed

  1. curate      — only real furniture, appliances and fixtures; loose clutter (shoes, bottles, bags, pillows...) and
                   anything smaller than ~25 cm is left out. Fewer, better objects.
  2. clean image — each object's crop from the video becomes a studio product shot of the same object (complete,
                   unoccluded, nothing lying on it): Qwen-Image-Edit-2511 (gen/clean_image.py)
  3. generate    — TRELLIS.2 from that image, with its own PBR textures (base colour / roughness / metallic) — no
                   photo projection, so no baked shadows, blur or other objects' pixels. Large furniture at 1024³ and
                   several seeds; the candidate whose renders look most like the clean image wins (SigLIP 2)
  4. place       — fitted to the object's observed 3D points (uniform scale, yaw), box-like fixtures stretched to
                   their measured box; yaws snapped to the walls, everything on the floor and inside the room
  5. room        — flat floor / walls / ceiling with uniform materials coloured from the photos, skirting boards,
                   doors and windows as clean framed panels, ceiling lights as emissive panels
Writes scene.glb, scene.json, nav.json, pois.json, floorplan.png and lookdev/ sheets (reference vs renders).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_scene as B  # noqa: E402
import geometry as G  # noqa: E402

CLUTTER = {"pillow", "shoe", "slipper", "bottle", "jar", "pot", "pan", "kettle", "clothes", "bag", "backpack",
           "laptop", "box", "basket", "vase", "speaker", "clock"}
SMALL_OK = {"lamp", "plant", "bin", "trash can", "bucket", "suitcase", "stool", "ottoman"}   # keep from 20 cm
HERO = {"sofa", "armchair", "chair", "bed", "table", "coffee table", "desk", "ottoman", "refrigerator", "cabinet",
        "wardrobe", "counter", "washing machine", "television", "shelf", "stool", "bench"}
FITTED_BOX = {"refrigerator", "cabinet", "wardrobe", "counter", "washing machine", "television", "painting", "mirror",
              "shelf", "air conditioner", "water dispenser", "stove", "sink"}
WALL = {"painting", "mirror", "television", "air conditioner"}
MAX_OBJECTS = 32
HEIGHT = {"chair": (0.78, 1.0), "armchair": (0.75, 1.0), "sofa": (0.7, 1.0), "table": (0.68, 0.8),
          "desk": (0.7, 0.8), "coffee table": (0.32, 0.5), "ottoman": (0.36, 0.5), "stool": (0.45, 0.8),
          "bed": (0.45, 1.2), "refrigerator": (1.4, 2.0), "bench": (0.4, 0.5), "suitcase": (0.5, 0.8),
          "trash can": (0.3, 0.7), "bin": (0.3, 0.7)}
FLAT = {"rug"}
EMPTY_TOP = {"table", "desk", "coffee table", "counter", "shelf", "cabinet", "bed", "ottoman", "bench", "stool"}
BACK_TO_WALL = {"sofa", "armchair", "bed", "bench", "cabinet", "television", "wardrobe", "shelf"}
MATERIAL = {   # room surfaces: roughness, metallic
    "floor": (0.55, 0.0), "wall": (0.92, 0.0), "ceiling": (0.95, 0.0), "skirting": (0.6, 0.0),
    "door": (0.55, 0.0), "frame": (0.5, 0.0), "glass": (0.05, 0.0),
}


def log_step(i, n, msg):
    print(f"step {i}/{n} ({100 * i / n:.1f}%) {msg}", flush=True)


# ── 1. curate ──────────────────────────────────────────────────────────────────

def curate(objects):
    keep, dropped = [], []
    for o in objects:
        big = max(o["size"])
        lab = o["label"]
        if lab in CLUTTER or (big < 0.3 and not (lab in SMALL_OK and big >= 0.2)):
            dropped.append(lab)
            continue
        keep.append(o)
    # most important first: big, often seen, confidently labelled
    keep.sort(key=lambda o: -(np.prod(np.maximum(o["size"], 0.05)) ** (1 / 3)) * np.sqrt(o["views"]) *
              o.get("label_confidence", 0.5))
    dropped += [o["label"] for o in keep[MAX_OBJECTS:]]
    return keep[:MAX_OBJECTS], dropped


UNITS = {"cabinet", "wardrobe", "counter"}


def world_aabb(o):
    """Axis-aligned footprint of a (wall-aligned) object box: (x0, x1, z0, z1, y0, y1)."""
    y = snap_yaw(o["yaw"], tol=np.radians(45))
    w, d = (o["size"][0], o["size"][2]) if abs(np.sin(y)) < 0.5 else (o["size"][2], o["size"][0])
    c = o["center"]
    return np.array([c[0] - w / 2, c[0] + w / 2, c[2] - d / 2, c[2] + d / 2, c[1] - o["size"][1] / 2, c[1] + o["size"][1] / 2])


def merge_units(objs, gap=0.15):
    """Cabinet fragments (one detection per door) side by side become one cabinet run."""
    units = [o for o in objs if o["label"] in UNITS]
    rest = [o for o in objs if o["label"] not in UNITS]
    groups = []
    for o in sorted(units, key=lambda o: -np.prod(o["size"])):
        a = world_aabb(o)
        for g in groups:
            b = g["box"]
            sep_x = max(a[0] - b[1], b[0] - a[1])
            sep_z = max(a[2] - b[3], b[2] - a[3])
            vo = min(a[5], b[5]) - max(a[4], b[4])
            if sep_x < gap and sep_z < gap and vo > 0.5 * min(a[5] - a[4], b[5] - b[4]) and \
                    (o["label"] == g["label"] or {o["label"], g["label"]} <= {"cabinet", "wardrobe"}):
                g["box"] = np.r_[np.minimum(a[[0, 2, 4]], b[[0, 2, 4]]), np.maximum(a[[1, 3, 5]], b[[1, 3, 5]])][[0, 3, 1, 4, 2, 5]]
                g["members"].append(o)
                break
        else:
            groups.append({"label": o["label"], "box": a, "members": [o]})
    out = list(rest)
    for g in groups:
        o = dict(max(g["members"], key=lambda m: np.prod(m["size"])))
        x0, x1, z0, z1, y0, y1 = g["box"]
        along_x = (x1 - x0) >= (z1 - z0)
        o["center"] = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
        o["size"] = [x1 - x0, y1 - y0, z1 - z0] if along_x else [z1 - z0, y1 - y0, x1 - x0]
        o["yaw"] = 0.0 if along_x else np.pi / 2
        o["merged"] = [m["id"] for m in g["members"]]
        out.append(o)
    return out


def photo_colour(understand, o):
    """Median colour of the object's own pixels in its best views."""
    cs = []
    for v in o.get("best_views", [])[:3]:
        a = np.asarray(Image.open(os.path.join(understand, v["file"])).convert("RGBA"), np.float32) / 255
        m = a[..., 3] > 0.5
        if m.sum() > 50:
            cs.append(np.median(a[..., :3][m], 0))
    return np.median(cs, 0) if cs else np.array([0.75, 0.72, 0.68])


def cabinet_unit(o, colour, cam):
    """A clean kitchen/storage unit: carcass, evenly split doors with shadow gaps, bar handles, worktop on counters."""
    W, H, D = o["size"]
    lab = o["label"]
    D = max(D, B.MIN_DEPTH.get(lab, 0.35))
    if lab in B.BOX:
        (wl, wh), (hl, hh), (dl, dh) = B.BOX[lab]
        W, H, D = max(W, wl), float(np.clip(H, hl, hh)), float(np.clip(D, dl, dh))
    body_c = polish_colour(colour, "furniture")
    door_c = body_c
    parts = [(trimesh.creation.box(extents=[W, H, D]), [0, 0, 0], pbr(np.clip(body_c * 0.82, 0, 1), 0.6))]
    top = 0.0
    if lab == "counter":
        top = 0.035
        parts.append((trimesh.creation.box(extents=[W + 0.02, top, D + 0.03]), [0, H / 2 + top / 2, 0.015],
                      pbr(np.clip(body_c * 0.7, 0, 1), 0.35)))
    n = max(1, int(round(W / (0.6 if lab != "wardrobe" else 0.5))))
    dw = W / n
    wall_hung = (o["center"][1] - o["size"][1] / 2) > 1.0
    for k in range(n):
        x = -W / 2 + dw * (k + 0.5)
        parts.append((trimesh.creation.box(extents=[dw - 0.006, H - 0.012, 0.018]), [x, 0, D / 2 + 0.009],
                      pbr(door_c, 0.45)))
        hx = x + (dw / 2 - 0.05) * (1 if k % 2 == 0 else -1)
        hy = (-H / 2 + 0.09) if wall_hung else (H / 2 - 0.09 if lab != "wardrobe" else 0)
        bar = trimesh.creation.cylinder(radius=0.007, height=min(0.16, 0.6 * H))
        bar.apply_translation([0, 0, 0])
        parts.append((bar, [hx, hy, D / 2 + 0.03], pbr([0.78, 0.78, 0.8], 0.25, 1.0)))
    meshes = []
    for m, off, mat in parts:
        m.apply_translation(off)
        meshes.append(with_material(m, mat))
    # orientation: doors (+Z) towards the camera that saw it; stand on the floor or hang at the measured height
    best = None
    for yaw in (-o["yaw"], -o["yaw"] + np.pi):
        R = trimesh.transformations.rotation_matrix(yaw, [0, 1, 0])
        d = (cam - np.array(o["center"])) if cam is not None else np.array([0, 0, 1.0])
        sc = float((R[:3, :3] @ [0, 0, 1.0])[[0, 2]] @ d[[0, 2]])
        if best is None or sc > best[0]:
            best = (sc, snap_yaw(yaw))
    yaw = best[1]
    R = trimesh.transformations.rotation_matrix(yaw, [0, 1, 0])
    front = R[:3, :3] @ [0, 0, 1.0]
    bottom = o["center"][1] - o["size"][1] / 2
    yb = bottom if wall_hung else 0.0
    # the camera saw the front: the box extends backwards from it, towards the wall
    seen_d = o["size"][2]
    c = np.array(o["center"]) - front * max(0.0, (D - seen_d) / 2)
    Tm = np.eye(4)
    Tm[:3, 3] = [c[0], yb + H / 2, c[2]]
    out = []
    for m in meshes:
        m.apply_transform(Tm @ R)
        out.append(m)
    return out, yaw


# ── 3. generate + choose ──────────────────────────────────────────────────────

class TexturedTrellis:
    def __init__(self):
        import torch
        root = os.path.expanduser("~/parallax/third_party")
        here = os.path.dirname(os.path.abspath(__file__))
        for p in (os.path.join(here, "shims"), os.path.join(root, "TRELLIS.2")):
            if p not in sys.path:
                sys.path.insert(0, p)
        os.environ.setdefault("ATTN_BACKEND", "flash_attn")
        os.environ.setdefault("SPARSE_ATTN_BACKEND", "flash_attn")
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        self.torch = torch
        self.pipe = Trellis2ImageTo3DPipeline.from_pretrained(os.path.join(root, "trellis2_local"))
        self.pipe.cuda()
        if getattr(self.pipe, "rembg_model", None) is not None:
            self.pipe.rembg_model.model.float()   # BiRefNet's remote code loads in fp16; its inputs are fp32

    def cutout(self, image):
        """The object alone (RGBA), by the pipeline's own background remover (BiRefNet)."""
        rb = self.pipe.rembg_model
        rb.to(self.pipe.device)
        out = rb(image.convert("RGB"))
        if getattr(self.pipe, "low_vram", False):
            rb.cpu()
        return out

    def __call__(self, image, out, seed=1, hero=False, thin=False):
        import o_voxel
        m = self.pipe.run(image, seed=seed, pipeline_type="1536_cascade" if thin else ("1024_cascade" if hero else "512"),
                          max_num_tokens=98304)[0]
        m.simplify(16777216)
        glb = o_voxel.postprocess.to_glb(
            vertices=m.vertices, faces=m.faces, attr_volume=m.attrs, coords=m.coords, attr_layout=m.layout,
            voxel_size=m.voxel_size, aabb=[[-0.5] * 3, [0.5] * 3], decimation_target=60000 if hero else 20000,
            texture_size=2048 if hero else 1024, remesh=True, remesh_band=1, remesh_project=0)
        glb.export(out)
        del m
        self.torch.cuda.empty_cache()


def load_textured(path):
    """The single textured mesh of a TRELLIS.2 GLB (Y up, front towards +Z), with its node transform applied."""
    sc = trimesh.load(path, force="scene", process=False)
    parts = []
    for node in sc.graph.nodes_geometry:
        M, g = sc.graph[node]
        parts.append(sc.geometry[g].copy().apply_transform(M))
    m = max(parts, key=lambda x: len(x.faces))
    mat = getattr(m.visual, "material", None)
    for k in ("baseColorTexture", "metallicRoughnessTexture", "normalTexture"):
        img = getattr(mat, k, None) if mat is not None else None
        if img is not None and getattr(img, "format", None) != "JPEG":
            import io
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=90)   # GLB embeds JPEG, not multi-MB PNGs
            buf.seek(0)
            setattr(mat, k, Image.open(buf))
    return m


def _lum(rgb):
    return rgb[..., :3].astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def polish_texture(mesh, ref, views):
    """Production finish on a generated asset's base colour: edge-preserving smoothing removes the generator's speckle
    and blotches (fabric stays fabric, edges stay sharp), and exposure is matched to the clean reference image."""
    import cv2
    import io
    mat = mesh.visual.material
    img = getattr(mat, "baseColorTexture", None)
    if img is None:
        return mesh
    a = np.asarray(img.convert("RGB"))
    a = cv2.bilateralFilter(a, 9, 28, 7)
    a = cv2.bilateralFilter(a, 5, 18, 5)
    r = np.asarray(ref.convert("RGB")).astype(np.float32)
    fg = _lum(r) < 240                                  # product shot on white: the object's pixels
    cur = [v[..., :3][v[..., 3] > 0].astype(np.float32) for v in views]
    cur = np.concatenate(cur) if cur else np.zeros((0, 3), np.float32)
    if fg.sum() > 100 and len(cur) > 100:
        # per-channel match in linear light (hue, saturation and exposure at once). Renders are shaded, so
        # compare the brighter halves of both — lit surfaces carry the albedo
        lin = lambda x: (x / 255.0) ** 2.2   # noqa: E731
        rf, cf = r[fg], cur
        rf = rf[_lum(rf) >= np.percentile(_lum(rf), 50)]
        cf = cf[_lum(cf) >= np.percentile(_lum(cf), 50)]
        g = np.clip(np.median(lin(rf), 0) / np.maximum(np.median(lin(cf), 0), 1e-4), 0.6, 3.0)
        g = g / max(1.0, g.max() / 3.0)
        gm = float(np.exp(np.log(g).mean()))
        g = gm * np.clip(g / gm, 0.93, 1.07)          # brightness freely, colour balance only gently (no lime desks)
        g = np.minimum(g, 1.8)                        # never wash a material out
        L = lin(a.astype(np.float32)) * g
        hi = float(np.percentile(L @ np.array([0.2126, 0.7152, 0.0722], np.float32), 99))
        if hi > 0.8:                                  # keep highlights below clipping (no bleached wood)
            L = L * (0.8 / hi)
        a = (np.clip(L, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=92)
    buf.seek(0)
    mat.baseColorTexture = Image.open(buf)
    return mesh


def integrity(mesh):
    """Fraction of the surface in the largest connected piece (1.0 = one solid object)."""
    try:
        parts = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True).split(only_watertight=False)
        if len(parts) <= 1:
            return 1.0
        areas = np.array([p.area for p in parts])
        diag = np.linalg.norm(mesh.extents)
        small = np.array([np.linalg.norm(p.extents) < 0.15 * diag for p in parts])
        return float(1 - areas[small].sum() / areas.sum())   # crumbs and floating bits, not legs or shelves
    except Exception:  # noqa: BLE001
        return 1.0


class Judge:
    """SigLIP 2 image similarity between a candidate's renders and the clean reference image."""

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoProcessor
        name = "google/siglip2-so400m-patch14-384"
        self.torch = torch
        self.proc, self.model = AutoProcessor.from_pretrained(name), AutoModel.from_pretrained(name).to("cuda").eval()

    def embed(self, images):
        with self.torch.no_grad():
            x = self.proc(images=images, return_tensors="pt").to("cuda")
            e = self.model.get_image_features(**x)
            e = e.pooler_output if hasattr(e, "pooler_output") else e
            return self.torch.nn.functional.normalize(e.float(), dim=-1)

    def cleanliness(self, image, label):
        """P(clean, plain, intact product) vs (cracked, cluttered, damaged) — SigLIP zero-shot."""
        texts = [f"a studio photo of a clean new {label} with plain smooth intact surfaces",
                 f"a photo of a {label} with cracks, holes, clutter or things lying on it",
                 f"a photo of a broken or damaged {label}"]
        with self.torch.no_grad():
            x = self.proc(text=texts, images=[image.convert("RGB")], padding="max_length", max_length=64,
                          return_tensors="pt").to("cuda")
            p = self.torch.softmax(self.model(**x).logits_per_image, -1)[0]
        return float(p[0])

    def score(self, ref, renders):
        e = self.embed([ref.convert("RGB")] + [Image.fromarray(r[..., :3]) for r in renders])
        return float((e[1:] @ e[0]).max())


# ── 4. place ──────────────────────────────────────────────────────────────────

def snap_yaw(yaw, tol=np.radians(14)):
    k = np.round(yaw / (np.pi / 2)) * (np.pi / 2)
    return k if abs(yaw - k) < tol else yaw


def yaw_matrix(yaw, about):
    R = trimesh.transformations.rotation_matrix(yaw, [0, 1, 0], point=about)
    return R


def box_place(mesh, o, cam):
    """Stretch a generated box-like fixture to its measured (prior-clipped) box, front towards the camera."""
    size = list(o["size"])
    size[0] = max(size[0], 0.05)
    size[2] = max(size[2], B.MIN_DEPTH.get(o["label"], 0.05))
    if o["label"] in B.BOX:
        size = [float(np.clip(v, lo, hi)) for v, (lo, hi) in zip(size, B.BOX[o["label"]])]
    lo, hi = mesh.bounds
    ext = np.maximum(hi - lo, 1e-6)
    # the generator may put the wide side along Z: keep its proportions, map its longer horizontal axis to width
    swap = ext[2] > 1.3 * ext[0] and size[0] > size[2]
    M = np.eye(4)
    M[:3, 3] = -(lo + hi) / 2
    if swap:
        M = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]) @ M
        ext = ext[[2, 1, 0]]
    S = np.diag([size[0] / ext[0], size[1] / ext[1], size[2] / ext[2], 1.0])
    best = None
    for yaw in (-o["yaw"], -o["yaw"] + np.pi):
        R = trimesh.transformations.rotation_matrix(yaw, [0, 1, 0])
        front = R[:3, :3] @ np.array([0, 0, 1.0])
        d = (cam - np.array(o["center"])) if cam is not None else np.zeros(3)
        s = float(front[[0, 2]] @ d[[0, 2]])
        if best is None or s > best[0]:
            best = (s, yaw)
    yaw = snap_yaw(best[1])
    R = trimesh.transformations.rotation_matrix(yaw, [0, 1, 0])
    bottom = o["center"][1] - o["size"][1] / 2
    on_floor = o["label"] not in WALL and (o.get("support") == "floor" or bottom < 0.25)
    yb = 0.0 if on_floor else bottom
    Tr = np.eye(4)
    Tr[:3, 3] = [o["center"][0], yb + size[1] / 2, o["center"][2]]
    return Tr @ R @ S @ M, yaw


def wall_dist(c, d, room_poly, far=20.0):
    """Distance from c along direction d (x/z) to the room's boundary."""
    from shapely.geometry import LineString, Point
    line = LineString([tuple(c), tuple(c + d * far)])
    hit = line.intersection(room_poly.exterior)
    if hit.is_empty:
        return far
    pts = [hit] if hit.geom_type == "Point" else list(getattr(hit, "geoms", [hit]))
    return min(Point(c).distance(p) for p in pts)


def keep_inside(mesh, room_poly, margin=0.01):
    """Push an object back inside the room if it pokes through a wall (it never should)."""
    from shapely.geometry import MultiPoint
    from shapely import affinity
    fp = MultiPoint(np.asarray(mesh.vertices)[::max(1, len(mesh.vertices) // 2000)][:, [0, 2]]).convex_hull
    inner = room_poly.buffer(-margin)
    if inner.contains(fp) or fp.area > inner.area:
        return np.zeros(2)
    c = np.array(inner.centroid.coords[0])
    f = np.array(fp.centroid.coords[0])
    d = c - f
    L = np.linalg.norm(d)
    if L < 1e-6:
        return np.zeros(2)
    d /= L
    for t in np.arange(0.02, 1.0, 0.02):
        if inner.contains(affinity.translate(fp, d[0] * t, d[1] * t)):
            return d * t
    return np.zeros(2)


def rug_mesh(o, img):
    """A rug: a 1 cm slab with the clean top-down image of the rug as its texture."""
    W, D = max(o["size"][0], 0.5), max(o["size"][2], 0.4)
    a = np.asarray(img.convert("RGB"))
    nonwhite = (a.astype(np.int16).sum(-1) < 720)
    ys, xs = np.nonzero(nonwhite)
    if len(ys) > 500:
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    tex = Image.fromarray(a).resize((1024, max(64, int(1024 * D / W))))
    import io
    buf = io.BytesIO()
    tex.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    v = np.array([[-W / 2, 0.012, -D / 2], [W / 2, 0.012, -D / 2], [W / 2, 0.012, D / 2], [-W / 2, 0.012, D / 2]])
    top = trimesh.Trimesh(v, [[0, 2, 1], [0, 3, 2]], process=False)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
    top.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.open(buf), roughnessFactor=0.95, metallicFactor=0.0))
    yaw = snap_yaw(-o["yaw"])
    top.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0, 1, 0]))
    top.apply_translation([o["center"][0], 0, o["center"][2]])
    return top


def resolve_overlaps(items, objs, graph_objs, room_path):
    """A clean scene has no two things in the same place. Same kind and mostly overlapping: one object seen twice,
    keep the better one. Otherwise: slide the smaller one out of the bigger along the shortest way."""
    from shapely.geometry import MultiPoint
    from shapely import affinity
    mesh = {n: m for n, m, k in items}
    fp = {}
    for o in objs:
        v = np.asarray(mesh[o["node"]].vertices)
        fp[o["node"]] = MultiPoint(v[::max(1, len(v) // 3000)][:, [0, 2]]).convex_hull
    def yr(o):
        b = mesh[o["node"]].bounds
        return b[0][1], b[1][1]
    def quality(o):
        return o.get("look_score", 0.5) * np.sqrt(graph_objs.get(o["id"], {}).get("views", 1))
    gone = set()
    order = sorted(objs, key=lambda o: -fp[o["node"]].area)
    for i, a in enumerate(order):
        if a["node"] in gone:
            continue
        for b in order[i + 1:]:
            if b["node"] in gone or ((a["label"] in WALL or b["label"] in WALL) and a["label"] != b["label"]):
                continue
            (a0, a1), (b0, b1) = yr(a), yr(b)
            if min(a1, b1) - max(a0, b0) < 0.05:
                continue                                    # one above the other (a shelf over a desk)
            A, Bp = fp[a["node"]], fp[b["node"]]
            inter = A.intersection(Bp).area
            if inter < 1e-4:
                continue
            frac = inter / max(min(A.area, Bp.area), 1e-6)
            same = a["label"] == b["label"] or any(a["label"] in g and b["label"] in g for g in B.SAME_KIND)
            if same and frac > 0.25:
                loser = b if quality(a) >= quality(b) else a
                gone.add(loser["node"])
                if loser is a:
                    break
                continue
            if a["label"] in ("table", "desk") and b["label"] in ("chair", "stool") and frac < 0.12:
                continue                                    # just the seat edge under the desk is fine
            # slide b out of a along the axis of least penetration (x or z), staying inside the room
            ax0, az0, ax1, az1 = A.bounds
            bx0, bz0, bx1, bz1 = Bp.bounds
            moves = [(ax1 - bx0, 0), (ax0 - bx1, 0), (0, az1 - bz0), (0, az0 - bz1)]
            moves = sorted(moves, key=lambda d: abs(d[0]) + abs(d[1]))
            moved = False
            for dx, dz in moves:
                dx, dz = dx + np.sign(dx) * 0.03, dz + np.sign(dz) * 0.03
                if abs(dx) + abs(dz) > 2.5:
                    break
                B2 = affinity.translate(Bp, dx, dz)
                if room_path.buffer(-0.01).contains(B2) and not any(
                        B2.intersection(fp[c["node"]]).area > 0.1 * B2.area for c in objs
                        if c["node"] not in (b["node"], a["node"]) and c["node"] not in gone and c["label"] not in WALL):
                    mesh[b["node"]].apply_translation([dx, 0, dz])
                    fp[b["node"]] = B2
                    b["center"] = [b["center"][0] + dx, b["center"][1], b["center"][2] + dz]
                    b["footprint"] = [[x + dx, z + dz] for x, z in b["footprint"]]
                    moved = True
                    break
            if not moved and frac > 0.3:
                gone.add(b["node"])                         # nowhere clean to put it: leave it out
    if gone:
        print(f"[polish] {len(gone)} objects were the same thing seen twice: {sorted(gone)}", flush=True)
    return [it for it in items if it[0] not in gone], [o for o in objs if o["node"] not in gone]


# ── 5. room ───────────────────────────────────────────────────────────────────

def pbr(rgb, rough, metal=0.0, emissive=None, alpha=None):
    c = [int(np.clip(v * 255, 0, 255)) for v in rgb] + [int(255 * (alpha if alpha is not None else 1))]
    return trimesh.visual.material.PBRMaterial(
        baseColorFactor=c, roughnessFactor=rough, metallicFactor=metal,
        emissiveFactor=emissive, alphaMode="BLEND" if alpha is not None else None, doubleSided=False)


def with_material(mesh, mat):
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(material=mat)
    return mesh


def surface_colours(frames, T, poly, height, panels):
    """Median photo colour of floor, walls, ceiling and each door/window panel (exact visibility via the baker)."""
    from texture import TextureBaker
    shell = B.shell_mesh(poly, height)
    items = [("room_shell", shell, "shell")] + [(f"p{i}", m, "panel") for i, (_, m) in enumerate(panels)]
    baked = TextureBaker(frames, T).bake(items, {}, gain="auto")
    out = {}

    def face_cols(m):
        img = np.asarray(m.visual.material.baseColorTexture.convert("RGB"), np.float32) / 255
        uv = m.visual.uv[m.faces].mean(1)
        H, W = img.shape[:2]
        px = np.clip((uv[:, 0] * (W - 1)).astype(int), 0, W - 1)
        py = np.clip(((1 - uv[:, 1]) * (H - 1)).astype(int), 0, H - 1)
        return img[py, px]

    m, _ = baked["room_shell"]
    cols = face_cols(m)
    n = m.face_normals[:, 1]
    for k, sel in (("floor", n > 0.9), ("ceiling", n < -0.9), ("wall", np.abs(n) <= 0.9)):
        c = cols[sel]
        if len(c) < 10:
            out[k] = np.array([0.85, 0.85, 0.85])
            continue
        lum = c @ [0.2126, 0.7152, 0.0722]
        lit = c[lum >= np.percentile(lum, 50)]   # the lit half: shade under furniture and reflections out
        out[k] = np.median(lit, 0)
    for i in range(len(panels)):
        mm, cov = baked[f"p{i}"]
        out[f"p{i}"] = np.median(face_cols(mm), 0)
    return out


def polish_colour(c, kind):
    """Photos see surfaces under room light (greyish, often colour-cast). Lift them to clean albedos."""
    c = np.asarray(c, np.float64)
    lum = float(c @ [0.2126, 0.7152, 0.0722])
    grey = np.full(3, lum)
    sat = {"wall": 0.3, "ceiling": 0.15, "floor": 0.35}.get(kind, 0.9)
    c = grey + sat * (c - grey)
    lift = {"wall": (0.78, 0.94), "ceiling": (0.86, 0.97), "floor": (0.45, 0.82), "door": (0.3, 0.85),
            "furniture": (0.15, 0.9)}.get(kind, (0.2, 0.9))
    target = float(np.clip(lum * 1.25, *lift))
    return np.clip(c * target / max(lum, 1e-3), 0, 1)


def room_meshes(poly, height, cols):
    """Floor, walls, ceiling and skirting as separate clean pieces."""
    from shapely.geometry import Polygon
    P = Polygon(poly).buffer(0)
    if P.geom_type != "Polygon":
        P = max(P.geoms, key=lambda g: g.area)
    poly = np.array(P.exterior.coords)[:-1]
    if Polygon(poly).exterior.is_ccw is False:
        poly = poly[::-1]
    v2, f2 = trimesh.creation.triangulate_polygon(P)
    floor = trimesh.Trimesh(np.c_[v2[:, 0], np.zeros(len(v2)), v2[:, 1]], f2, process=True)
    if floor.face_normals[:, 1].mean() < 0:
        floor.invert()
    ceil = trimesh.Trimesh(np.c_[v2[:, 0], np.full(len(v2), height), v2[:, 1]], f2, process=True)
    if ceil.face_normals[:, 1].mean() > 0:
        ceil.invert()
    walls, skirt = [], []
    sk_h, sk_t = 0.08, 0.012
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        V = np.array([[a[0], 0, a[1]], [b[0], 0, b[1]], [b[0], height, b[1]], [a[0], height, a[1]]])
        w = trimesh.Trimesh(V, [[0, 1, 2], [0, 2, 3]], process=False)
        mid = (V[0] + V[1]) / 2
        inward = np.array([P.centroid.x, 0, P.centroid.y]) - mid
        if w.face_normals[0] @ inward < 0:
            w.invert()
        walls.append(w)
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        nrm = w.face_normals[0][[0, 2]]
        L = np.linalg.norm(b - a)
        if L > 0.1:
            box = trimesh.creation.box(extents=[L, sk_h, sk_t])
            R = trimesh.transformations.rotation_matrix(-np.arctan2(d[1], d[0]), [0, 1, 0])
            box.apply_transform(R)
            c = (a + b) / 2 + nrm * sk_t / 2
            box.apply_translation([c[0], sk_h / 2, c[1]])
            skirt.append(box)
    wall = trimesh.util.concatenate(walls)
    skirt_c = np.clip(polish_colour(cols["wall"], "wall") * 0.97, 0, 1)
    return [("room_shell", with_material(wall, pbr(polish_colour(cols["wall"], "wall"), *MATERIAL["wall"])), "shell"),
            ("room_floor", with_material(floor, pbr(polish_colour(cols["floor"], "floor"), *MATERIAL["floor"])), "floor"),
            ("room_ceiling", with_material(ceil, pbr(polish_colour(cols["ceiling"], "ceiling"), *MATERIAL["ceiling"])), "ceiling"),
            ("room_skirting", with_material(trimesh.util.concatenate(skirt), pbr(skirt_c, *MATERIAL["skirting"])), "trim")]


def framed_panel(p, colour, poly_path):
    """A door (frame + slightly inset leaf + handle) or a window (frame + mullion + glass) on its wall."""
    w, h = p["width"], p["height"]
    fr = 0.05
    parts = []
    if p["label"] == "door":
        leaf = polish_colour(colour, "door")
        parts.append(("leaf", trimesh.creation.box(extents=[w - 2 * fr, h - fr, 0.035]), [0, (h - fr) / 2 - h / 2, 0.0],
                      pbr(leaf, *MATERIAL["door"])))
        frame_c = np.clip(leaf * 0.85, 0, 1)
        parts += [("frame", trimesh.creation.box(extents=[fr, h, 0.07]), [-w / 2 + fr / 2, 0, 0], pbr(frame_c, *MATERIAL["frame"])),
                  ("frame", trimesh.creation.box(extents=[fr, h, 0.07]), [w / 2 - fr / 2, 0, 0], pbr(frame_c, *MATERIAL["frame"])),
                  ("frame", trimesh.creation.box(extents=[w, fr, 0.07]), [0, h / 2 - fr / 2, 0], pbr(frame_c, *MATERIAL["frame"])),
                  ("handle", trimesh.creation.cylinder(radius=0.012, height=0.14), [w / 2 - fr - 0.08, -0.05, 0.035],
                   pbr([0.75, 0.75, 0.75], 0.3, 1.0))]
    else:
        frame_c = np.array([0.93, 0.93, 0.92])
        parts += [("glass", trimesh.creation.box(extents=[w - 2 * fr, h - 2 * fr, 0.01]), [0, 0, -0.01],
                   pbr([0.62, 0.74, 0.82], MATERIAL["glass"][0], 0.0, emissive=[0.25, 0.3, 0.34], alpha=0.55)),
                  ("frame", trimesh.creation.box(extents=[fr, h, 0.06]), [-w / 2 + fr / 2, 0, 0], pbr(frame_c, *MATERIAL["frame"])),
                  ("frame", trimesh.creation.box(extents=[fr, h, 0.06]), [w / 2 - fr / 2, 0, 0], pbr(frame_c, *MATERIAL["frame"])),
                  ("frame", trimesh.creation.box(extents=[w, fr, 0.06]), [0, h / 2 - fr / 2, 0], pbr(frame_c, *MATERIAL["frame"])),
                  ("frame", trimesh.creation.box(extents=[w, fr, 0.06]), [0, -h / 2 + fr / 2, 0], pbr(frame_c, *MATERIAL["frame"])),
                  ("frame", trimesh.creation.box(extents=[0.03, h, 0.05]), [0, 0, 0], pbr(frame_c, *MATERIAL["frame"]))]
    a, b = p["seg_ab"]
    ab = (b - a) / np.linalg.norm(b - a)
    ctr = a + ab * p["t"] * p["L"]
    normal = np.array([-ab[1], ab[0]])
    from shapely.geometry import Point
    if not poly_path.contains(Point(*(ctr + normal * 0.1))):
        normal = -normal
    yaw = float(np.arctan2(ab[1], ab[0]))
    R = trimesh.transformations.rotation_matrix(-yaw, [0, 1, 0])
    if (R[:3, :3] @ [0, 0, 1.0])[[0, 2]] @ normal < 0:
        R = trimesh.transformations.rotation_matrix(-yaw + np.pi, [0, 1, 0])
    base = np.array([ctr[0] + normal[0] * 0.035, p["y0"] + h / 2, ctr[1] + normal[1] * 0.035])
    out = []
    for name, m, off, mat in parts:
        if name == "handle":
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        m.apply_translation(off)
        m.apply_transform(R)
        m.apply_translation(base)
        out.append((name, with_material(m, mat)))
    return out


def light_panel(o):
    L = float(np.clip(max(o["size"][0], o["size"][2]), 0.6, 1.3))
    m = trimesh.creation.box(extents=[L, 0.04, 0.07])
    m.apply_transform(trimesh.transformations.rotation_matrix(-snap_yaw(o["yaw"]), [0, 1, 0]))
    m.apply_translation(o["center"])
    return with_material(m, pbr([1, 1, 1], 0.4, 0.0, emissive=[1.0, 0.98, 0.94]))


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--processed", required=True)
    ap.add_argument("--understand", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Space")
    ap.add_argument("--preview-dir")
    ap.add_argument("--seeds", type=int, default=2, help="candidates per large object (render-and-compare)")
    ap.add_argument("--max-fit-error", type=float, default=0.15)
    ap.add_argument("--no-clean-image", action="store_true", help="skip the product-shot step (use the masked crop)")
    ap.add_argument("--only", help="comma-separated object ids (development)")
    a = ap.parse_args()
    t0 = time.time()
    for d in ("raw", "clean", "lookdev"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    graph = json.load(open(os.path.join(a.understand, "scene_graph.json")))
    T = np.array(graph["world_from_vggt"])
    _, frames = G.load_dataset(a.processed)
    frame_by_name = {f["name"]: f for f in frames}
    room = graph["room"]
    poly, height = np.array(room["floor_polygon"]), room["ceiling_height"]
    from shapely.geometry import Polygon
    room_path = Polygon(poly).buffer(0)
    B.ROOM["path"] = room_path.buffer(0.05)

    objs, dropped = curate(merge_units(graph["objects"]))
    lights = []
    for o in sorted((o for o in objs if o["label"] == "light"), key=lambda o: -o["views"]):
        top = o["center"][1] + o["size"][1] / 2
        if top > height - 0.45 and all(np.hypot(o["center"][0] - q["center"][0], o["center"][2] - q["center"][2]) > 0.8
                                       for q in lights):
            lights.append(o)   # a ceiling light; glare on windows / reflections lower down is not
    units = [o for o in objs if o["label"] in UNITS]
    rugs = [o for o in objs if o["label"] in FLAT]
    gen_objs = [o for o in objs if o["label"] != "light" and o["label"] not in UNITS and o["label"] not in FLAT]
    if a.only:
        gen_objs = [o for o in gen_objs if o["id"] in a.only.split(",")]
    print(f"[polish] {len(gen_objs)} objects to generate, {len(units)} cabinet/counter units, {len(lights)} ceiling lights; left out {len(dropped)} small or "
          f"loose items ({', '.join(sorted(set(dropped)))})", flush=True)
    n_steps = 2 * len(gen_objs) + len(rugs) + 2
    step = 0

    def cam_of(o):
        fr = frame_by_name.get(o["best_views"][0]["frame"]) if o.get("best_views") else None
        return G.apply(T, fr["c2w"][:3, 3][None])[0] if fr is not None else None

    # 2. clean product images (one model at a time on the GPU)
    todo = [o for o in gen_objs + rugs if not os.path.exists(os.path.join(a.out, "clean", f"{o['id']}.png"))]
    if todo and a.no_clean_image:
        from clean_image import prepare
        for o in todo:
            prepare(B.clean_crop(os.path.join(a.understand, o["best_views"][0]["file"]))).save(
                os.path.join(a.out, "clean", f"{o['id']}.png"))
        todo = []
    if todo:
        from clean_image import CleanImager
        ci = CleanImager()
    judge0 = None
    for o in gen_objs + rugs:
        step += 1
        dst = os.path.join(a.out, "clean", f"{o['id']}.png")
        if not os.path.exists(dst):
            t = time.time()
            # furniture: product shots from two different video views, keep the cleaner one (a view where the
            # object was buried under clutter gives the edit model too little to go on)
            views = o["best_views"][:2] if o["label"] in HERO else o["best_views"][:1]
            shots = []
            for k, v in enumerate(views):
                crop = B.clean_crop(os.path.join(a.understand, v["file"]))
                ctxp = os.path.join(a.understand, v["file"].replace(".png", "_ctx.jpg"))
                img = ci(crop, o["label"], seed=k, context=Image.open(ctxp) if os.path.exists(ctxp) else None,
                         strict=o["label"] in EMPTY_TOP)
                if len(views) > 1:
                    img.save(os.path.join(a.out, "clean", f"{o['id']}_v{k}.png"))
                shots.append((img, v, crop, ctxp))
            if len(shots) > 1:
                judge0 = judge0 or Judge()
                sc = [judge0.cleanliness(im, o["label"]) for im, *_ in shots]
                img, v, crop, ctxp = shots[int(np.argmax(sc))]
                print(f"  ({o['id']}: cleanliness {', '.join(f'{x:.2f}' for x in sc)})", flush=True)
            else:
                img, v, crop, ctxp = shots[0]
            img.save(dst)
            log_step(step, n_steps, f"{o['id']}_{o['label']}: clean product image ({time.time() - t:.0f}s)")
            if a.preview_dir:
                os.makedirs(a.preview_dir, exist_ok=True)
                side = Image.new("RGB", (1024, 512), "white")
                side.paste(Image.open(os.path.join(a.understand, v["file"].replace(".png", "_ctx.jpg"))).convert("RGB").resize((512, 512)) if os.path.exists(ctxp) else crop.convert("RGB").resize((512, 512)), (0, 0))
                side.paste(img.convert("RGB").resize((512, 512)), (512, 0))
                side.save(os.path.join(a.preview_dir, "detect.jpg"), quality=85)
        else:
            log_step(step, n_steps, f"{o['id']}_{o['label']}: clean product image (cached)")
    if todo:
        ci.close()
        del ci

    # 3-4. generate, choose, place
    import render as R
    gen, judge = None, Judge()
    items, objs_out = [], []
    for o in gen_objs:
        step += 1
        t = time.time()
        hero = o["label"] in HERO   # seating and furniture always at 1024³ with candidates, even if half seen
        ref = Image.open(os.path.join(a.out, "clean", f"{o['id']}.png"))

        def candidates(ref, tag):
            nonlocal gen
            out = []
            for s in range(1, (a.seeds if hero else 1) + 1):
                raw = os.path.join(a.out, "raw", f"{o['id']}{tag}_s{s}.glb")
                if not os.path.exists(raw):
                    if out and time.time() - t > 300:
                        break   # a slow object (thin parts at 1024³ take long): one good candidate is enough
                    gen = gen or TexturedTrellis()
                    try:
                        gen(ref, raw, seed=s, hero=hero)
                    except Exception as e:  # noqa: BLE001 — e.g. an empty sparse structure; try the next seed
                        print(f"  ({o['id']}: seed {s} failed — {str(e)[:100]})", flush=True)
                        continue
                m = load_textured(raw)
                views = R.render_views(m, n=3, size=384, elev=15, az0=-35)
                whole = integrity(m)
                # a model in pieces (papers floating over a table, crumbs) is never the clean one
                out.append((judge.score(ref, views) * (1.0 if whole >= 0.95 else 0.6), f"{tag}s{s}", m, views, whole, ref))
            return out

        cands = candidates(ref, "")
        if not cands or max(c[0] for c in cands) < 0.6 or max(c[4] for c in cands) < 0.95:
            # the reference itself was the problem (things left on it, a bad crop): a stricter product shot, again
            alt = os.path.join(a.out, "clean", f"{o['id']}_r1.png")
            if not os.path.exists(alt):
                from clean_image import CleanImager
                ci2 = CleanImager()
                v = o["best_views"][min(1, len(o["best_views"]) - 1)]
                ctxp = os.path.join(a.understand, v["file"].replace(".png", "_ctx.jpg"))
                ci2(B.clean_crop(os.path.join(a.understand, v["file"])), o["label"], seed=7, strict=True,
                    context=Image.open(ctxp) if os.path.exists(ctxp) else None).save(alt)
                ci2.close()
                del ci2
            cands += candidates(Image.open(alt), "_r1")
            print(f"  ({o['id']}: retried from a stricter product shot)", flush=True)
        if not cands:
            log_step(step, n_steps, f"{o['id']}_{o['label']}: generation failed, left out")
            continue
        sc, seed, mesh, views, _, ref = max(cands, key=lambda c: c[0])
        mesh = polish_texture(mesh, ref, views)
        views = R.render_views(mesh, n=3, size=384, elev=15, az0=-35)
        R.sheet([np.asarray(ref.convert("RGBA").resize((384, 384)))] + views, cols=4).save(
            os.path.join(a.out, "lookdev", f"{o['id']}_{o['label'].replace(' ', '_')}.jpg"), quality=88)
        if a.preview_dir:
            Image.open(os.path.join(a.out, "lookdev", f"{o['id']}_{o['label'].replace(' ', '_')}.jpg")).save(
                os.path.join(a.preview_dir, "detect.jpg"))
        # place
        P = np.load(os.path.join(a.understand, "views", f"{o['id']}_points.npy"))
        cam = cam_of(o)
        method = "generated"
        if o["label"] in FITTED_BOX:
            M, yaw = box_place(mesh, o, cam)
            err = None
        else:
            proxy = B.simplify(trimesh.Trimesh(mesh.vertices, mesh.faces, process=False), 6000)
            # the proxy is re-centred by the fit: express the fit for the full mesh's frame (same bbox centre)
            # full 360° search: the reference is a product shot, not the video camera's view, so its front says
            # nothing about where the camera was
            _, err, fit = B._fit_upright(proxy, o, P)
            M = fit["matrix"]
            c_proxy = (proxy.bounds[0] + proxy.bounds[1]) / 2
            c_full = (mesh.bounds[0] + mesh.bounds[1]) / 2
            Tc = np.eye(4)
            Tc[:3, 3] = c_proxy - c_full
            M = M @ Tc
            yaw = fit["yaw"]
            limit = max(a.max_fit_error, 0.8 * B.LONGEST.get(o["label"], (0, 0))[1])
            if err > limit:   # the fit is unreliable: stretch the clean model to the measured box instead
                M, yaw = box_place(mesh, o, cam)
                method = "generated (box-fitted)"
        placed = mesh.copy()
        placed.apply_transform(M)
        if o["label"] in B.ORIENTED or o["label"] in FITTED_BOX:   # line furniture up with the walls
            ys = snap_yaw(yaw)
            if ys != yaw:
                c = (placed.bounds[0] + placed.bounds[1]) / 2
                placed.apply_transform(yaw_matrix(ys - yaw, c))   # yaw is a rotation_matrix(yaw) angle, as in the fit
                yaw = ys
        # seating and beds keep their back to the wall: if the front faces a nearby wall and the back is open, turn
        if o["label"] in BACK_TO_WALL:
            c = (placed.bounds[0] + placed.bounds[1]) / 2
            f = np.array([np.sin(yaw), np.cos(yaw)])          # rotation_matrix(yaw) maps +Z to (sin, cos) in x/z
            df, db = wall_dist(c[[0, 2]], f, room_path), wall_dist(c[[0, 2]], -f, room_path)
            if df < db and df < 1.2:
                placed.apply_transform(yaw_matrix(np.pi, c))
                yaw += np.pi
        # real-world proportions: a half-seen chair is still a full-size chair
        hr = HEIGHT.get(o["label"])
        if hr:
            h = placed.extents[1]
            k = float(np.clip(h, *hr) / max(h, 1e-6))
            if abs(k - 1) > 0.03:
                c = (placed.bounds[0] + placed.bounds[1]) / 2
                c[1] = placed.bounds[0][1]
                kk = np.array([1.0, k, 1.0]) if o["label"] in ("table", "desk", "coffee table") else np.full(3, k)
                S = np.diag([*kk, 1.0])                       # tables: longer legs, not a bigger top
                S[:3, 3] = c * (1 - kk)
                placed.apply_transform(S)
        # rest on the floor, stay inside the room
        bottom = o["center"][1] - o["size"][1] / 2
        if o["label"] in B.MIN_FOOT or o["label"] in HEIGHT or (o["label"] not in WALL and (o.get("support") == "floor" or bottom < 0.25)):
            placed.apply_translation([0, -placed.bounds[0][1], 0])
        if o["label"] not in WALL:
            dxz = keep_inside(placed, room_path)
            placed.apply_translation([dxz[0], 0, dxz[1]])
        if placed.bounds[1][1] > height:
            placed.apply_translation([0, height - placed.bounds[1][1] - 0.005, 0])
        name = f"{o['id']}_{o['label'].replace(' ', '_')}"
        items.append((name, placed, "object"))
        d, _ = cKDTree(np.asarray(placed.vertices)[::max(1, len(placed.vertices) // 20000)]).query(P[:2000])
        err = float(np.mean(np.minimum(d, 0.5)))
        b = placed.bounds
        from scipy.spatial import ConvexHull
        xz = np.asarray(placed.vertices)[:, [0, 2]]
        hv = xz[ConvexHull(xz[::max(1, len(xz) // 5000)]).vertices] if len(xz) > 3 else xz
        objs_out.append({"id": o["id"], "label": o["label"], "node": name, "method": method,
                         "center": np.round((b[0] + b[1]) / 2, 3).tolist(), "size": np.round(b[1] - b[0], 3).tolist(),
                         "yaw": round(float(yaw), 4), "bottom": round(float(b[0][1]), 3),
                         "footprint": np.round(hv, 3).tolist(), "fit_error_m": round(err, 3),
                         "faces": int(len(placed.faces)), "support": o.get("support"), "static": o.get("static", False),
                         "candidates": len(cands), "seed": seed, "look_score": round(sc, 3), "gen_s": round(time.time() - t, 1)})
        log_step(step, n_steps, f"{name}: {method}, {len(cands)} candidate(s), best look {sc:.2f}, fit {err:.3f} m, "
                 f"{len(placed.faces):,} faces")
    if gen is not None:
        del gen

    items, objs_out = resolve_overlaps(items, objs_out, {o["id"]: o for o in graph["objects"]}, room_path)
    for o in units:
        ms, yaw = cabinet_unit(o, photo_colour(a.understand, o), cam_of(o))
        name = f"{o['id']}_{o['label'].replace(' ', '_')}"
        for k, m in enumerate(ms):
            items.append((f"{name}_{k}" if k else name, m, "unit_part" if k else "object"))
        allv = np.concatenate([np.asarray(m.vertices) for m in ms])
        b = np.array([allv.min(0), allv.max(0)])
        objs_out.append({"id": o["id"], "label": o["label"], "node": name, "parts": [f"{name}_{k}" for k in range(1, len(ms))],
                         "method": "parametric unit", "center": np.round(b.mean(0), 3).tolist(),
                         "size": np.round(b[1] - b[0], 3).tolist(), "yaw": round(float(yaw), 4),
                         "bottom": round(float(b[0][1]), 3),
                         "footprint": np.round(allv[:, [0, 2]][[np.argmin(allv[:, 0]), np.argmax(allv[:, 0])]], 3).tolist(),
                         "fit_error_m": 0.0, "faces": int(sum(len(m.faces) for m in ms)), "support": o.get("support"),
                         "static": True, "merged": o.get("merged", [o["id"]])})
        x0, z0, x1, z1 = b[0][0], b[0][2], b[1][0], b[1][2]
        objs_out[-1]["footprint"] = [[round(x0, 3), round(z0, 3)], [round(x1, 3), round(z0, 3)], [round(x1, 3), round(z1, 3)], [round(x0, 3), round(z1, 3)]]
    for o in rugs:
        m = rug_mesh(o, Image.open(os.path.join(a.out, "clean", f"{o['id']}.png")))
        name = f"{o['id']}_rug"
        items.append((name, m, "rug"))
        b = m.bounds
        objs_out.append({"id": o["id"], "label": "rug", "node": name, "method": "flat textured", "static": True,
                         "center": np.round(b.mean(0), 3).tolist(), "size": np.round(b[1] - b[0], 3).tolist(),
                         "yaw": round(float(snap_yaw(-o["yaw"])), 4), "bottom": 0.0, "fit_error_m": 0.0,
                         "footprint": [], "faces": int(len(m.faces)), "support": "floor"})
    drop = B.dedupe([it for it in items if it[2] == "object"], objs_out, {o["id"]: o for o in graph["objects"]})
    if drop:
        print(f"[polish] removed {len(drop)} duplicates: {sorted(drop)}", flush=True)
        drop |= {p for o in objs_out if o["node"] in drop for p in o.get("parts", [])}
        items = [it for it in items if it[0] not in drop]
        objs_out = [o for o in objs_out if o["node"] not in drop]

    # 5. room
    step += 1
    panels = B.wall_panels(graph["architecture"], poly, height)
    cols = surface_colours(frames, T, poly, height, panels)
    room_items = room_meshes(poly, height, cols)
    segs = [(np.array(poly[i]), np.array(poly[(i + 1) % len(poly)])) for i in range(len(poly))]
    for i, (p, _) in enumerate(panels):
        p["seg_ab"] = segs[p["seg"]]
        for k, (part, m) in enumerate(framed_panel(p, cols[f"p{i}"], room_path)):
            room_items.append((f"{p['label']}_{p['seg']}_{p['t']:.2f}_{part}{k}", m, "panel"))
    for o in lights:
        room_items.append((f"{o['id']}_light", light_panel(o), "light"))
    log_step(step, n_steps, f"room: floor {room['floor_area']} m², {len(panels)} doors/windows, {len(lights)} lights")

    scene = trimesh.Scene()
    for n, m, k in room_items + items:
        scene.add_geometry(m, node_name=n, geom_name=n)
    scene.export(os.path.join(a.out, "scene.glb"))

    step += 1
    nav, walk, lo = B.nav_grid(poly, objs_out)
    spawn, yaw0 = B.spawn_point(walk, lo, nav["cellSize"])
    top = R.render(scene, *top_camera(poly, height), size=floorplan_size(poly))
    Image.fromarray(top[..., :3]).save(os.path.join(a.out, "floorplan.png"))
    if a.preview_dir:
        Image.fromarray(top[..., :3]).save(os.path.join(a.preview_dir, "scene.jpg"), quality=88)
    json.dump(nav, open(os.path.join(a.out, "nav.json"), "w"))
    pois, counts = [], {}
    for o in objs_out:
        counts[o["label"]] = counts.get(o["label"], 0) + 1
        o["name"] = o["label"].capitalize() + (f" {counts[o['label']]}" if counts[o["label"]] > 1 else "")
        pois.append({"id": o["id"], "name": o["name"], "category": "facility" if o["static"] else "item",
                     "tags": [o["label"], o["method"]], "position": [o["center"][0], 0.0, o["center"][2]],
                     "zone": {"type": "polygon", "points": o["footprint"]}})
    json.dump(pois, open(os.path.join(a.out, "pois.json"), "w"), indent=1)
    manifest = {"name": a.name, "units": "metres", "mesh": "scene.glb", "nav": "nav.json", "pois": "pois.json",
                "eyeHeight": 1.6, "spawn": {"position": [spawn[0], 1.6, spawn[1]], "yaw": yaw0},
                "bounds": {"min": [float(poly[:, 0].min()), 0.0, float(poly[:, 1].min())],
                           "max": [float(poly[:, 0].max()), float(height), float(poly[:, 1].max())]},
                "room": room, "assets": objs_out, "capturePath": [], "materials": "pbr",
                "pipeline": {"kind": "compositional", "style": "polished", "seconds": round(time.time() - t0),
                             "left_out": sorted(set(dropped))}}
    json.dump(manifest, open(os.path.join(a.out, "scene.json"), "w"), indent=1)
    log_step(step, n_steps, "scene written")
    print(f"[build] {len(objs_out)} objects ({len(objs_out)} generated, 0 parametric) in {time.time() - t0:.0f}s -> "
          f"{a.out}/scene.glb ({os.path.getsize(os.path.join(a.out, 'scene.glb')) / 1e6:.1f} MB)", flush=True)


def floorplan_size(poly, px=70):
    ext = np.ptp(poly, 0) + 0.4
    w, h = int(ext[0] * px) // 8 * 8, int(ext[1] * px) // 8 * 8
    return (max(h, 64), max(w, 64))


def top_camera(poly, height):
    """Orthographic top-down view (ceiling culled by the clip plane)."""
    lo, hi = poly.min(0) - 0.2, poly.max(0) + 0.2
    c = (lo + hi) / 2
    eye = np.array([c[0], height - 0.05, c[1]])
    from render import look_at
    V = look_at(eye, eye - [0, 1, 0], up=(0, 0, -1))
    hw, hh = (hi - lo) / 2
    near, far = 0.0, height + 1
    Pm = np.array([[1 / hw, 0, 0, 0], [0, 1 / hh, 0, 0], [0, 0, -2 / (far - near), -(far + near) / (far - near)], [0, 0, 0, 1]])
    return V, Pm


if __name__ == "__main__":
    main()
