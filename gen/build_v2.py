#!/usr/bin/env python3
"""
build_v2.py — the builder for a version-2 plan (gen/layout.py): generate every planned object and put it exactly
where the plan says, verified against the video.

    python gen/build_v2.py --processed work/x/processed --understand work/x/understand --out work/x/composed

  * every planned object is built (furniture down to keyboards and cups); only cables and loose paper are skipped
  * identical objects (same kind, same measured size, same look) share one generated asset — four matching chairs
    are generated once, which is faster and keeps them identical as they are in reality
  * clean studio reference (gen/clean_image.py) → TRELLIS.2 with its own PBR textures (gen/polish.py)
  * placement (gen/fit.py): each candidate is stretched into its plan box and registered against the video — its
    silhouette rendered into the real frames vs the tracked masks; the candidate that agrees best with the video wins
    (looks only break ties). The plan is the authority: an asset may move ≤ 8 cm, turn ≤ 15°, rescale ≤ 10%
  * checks: objects stand exactly on the floor or on their measured support surface, never through an observed wall;
    per-object agreement (IoU with the video) is reported and objects that disagree are flagged in scene.json
  * room: the floor that was seen, walls only where walls were observed (and only as far as they were), no ceiling
    unless one was seen
"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_scene as B  # noqa: E402
import fit as FIT  # noqa: E402
import geometry as G  # noqa: E402
import library as LIB  # noqa: E402
import templates as TP  # noqa: E402
import polish as PL  # noqa: E402

SKIP = {"cable", "paper", "power strip"}
THIN = {"stand", "tripod", "chair", "stool", "lamp"}                 # thin legs: highest generation resolution
FLAT_TOP = {"table", "desk", "coffee table", "counter", "cabinet", "shelf", "wardrobe"}
FLAT_FRONT = {"television", "whiteboard", "monitor", "picture frame"}
# a tidy build (the clean look): loose clutter stays in the plan but isn't built unless you edit or add it
# PARALLAX_QUALITY=accurate builds loose clutter too (only junk stays out) and thin parts at 1536³
ACCURATE = os.environ.get("PARALLAX_QUALITY", "fast") == "accurate"
TIDY = {"bag", "backpack", "power strip", "cable", "paper", "clothes", "pillow", "router"} if ACCURATE else \
    {"bag", "backpack", "computer mouse", "phone", "book", "notebook", "cup", "mug", "bottle", "box", "toy car",
     "pillow", "clothes", "router", "basket", "trash can", "bin", "tripod", "fan", "power strip", "cable", "paper"}
FLOOR_PROMPT = ("Turn this top-down photo of a floor into a clean, seamless, tileable texture of exactly this floor "
                "material: the same pattern, colours, fibre or grain and scale, evenly lit, no shadows, no objects, "
                "no furniture, no feet, no perspective, perfectly flat top-down, the pattern filling the whole image.")
FLAT = {"rug"}
# built straight from the video, no generation: flat wall pieces as a thin panel with the real picture on its face, and
# small round decor as a turned (lathe) shape from its silhouette. More faithful than a generated guess, and seconds
# instead of ~1.5 min each (a picture wall alone was 29 of 80 generated objects)
PANEL = {"picture frame", "painting", "poster", "mirror", "whiteboard", "clock"}
LATHE = {"vase", "cup", "mug", "bottle", "bowl", "jar", "candle"}
HERO = {"sofa", "armchair", "chair", "bean bag", "bed", "table", "coffee table", "desk", "cabinet", "wardrobe",
        "shelf", "television", "refrigerator", "counter", "bench", "whiteboard", "stand"}
AGREE_OK = 0.55
REJECT = 0.3               # below this the video contradicts the object: it is left out (and reported)
LAYOUT_SQUARE = {"table", "desk", "cabinet", "wardrobe", "shelf", "bookshelf", "counter", "whiteboard", "television",
                 "printer", "monitor", "keyboard", "laptop"}            # mean IoU with the video above which a placement counts as verified


def log_step(i, n, msg):
    print(f"step {i}/{n} ({100 * i / n:.1f}%) {msg}", flush=True)


def load_masks(understand, oid):
    path = os.path.join(understand, "views", f"{oid}_masks.npz")
    if not os.path.exists(path):
        return {}
    z = np.load(path)
    sh = tuple(z["shape"])
    return {f: np.unpackbits(z[f"m{i}"])[:np.prod(sh)].reshape(sh).astype(bool) for i, f in enumerate(z["frames"].tolist())}


def share_groups(objs, understand, judge):
    """Objects that are copies of each other share one asset: same label, sizes within 15%, crops that look alike."""
    emb = {}
    objs = [o for o in objs if o.get("best_views")]
    for o in objs:
        im = Image.open(os.path.join(understand, o["best_views"][0]["file"])).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        emb[o["id"]] = judge.embed([bg.convert("RGB")])[0]
    rep = {}
    for o in sorted(objs, key=lambda o: -o["score"] * o["views"]):
        for r in {v for v in rep.values()}:
            ro = next(x for x in objs if x["id"] == r)
            if ro["label"] != o["label"]:
                continue
            a, b = np.sort(o["size"]), np.sort(ro["size"])
            if np.all(np.abs(a - b) <= 0.15 * np.maximum(a, b) + 0.02) and float(emb[o["id"]] @ emb[r]) > 0.88:
                rep[o["id"]] = r
                break
        else:
            rep[o["id"]] = o["id"]
    return rep


def tidy_overlaps(items, objs, room_poly, max_slide=0.25):
    """No two things in the same place. Same kind and heavily overlapping (>40%): one object seen twice — keep the
    one that agrees better with the video. Different things intersecting: slide the smaller apart, at most
    `max_slide` (the plan stays the authority). Objects edited by hand are never touched."""
    from shapely import affinity
    from shapely.geometry import MultiPoint
    mesh = {n: m for n, m, k in items}
    fp, yr = {}, {}
    for o in objs:
        m = mesh.get(o["node"])
        if m is None:
            continue
        v = np.asarray(m.vertices)
        fp[o["node"]] = MultiPoint(v[::max(1, len(v) // 2000)][:, [0, 2]]).convex_hull
        yr[o["node"]] = (m.bounds[0][1], m.bounds[1][1])
    gone, moved = set(), 0
    order = sorted([o for o in objs if o["node"] in fp], key=lambda o: -fp[o["node"]].area)
    for i, a in enumerate(order):
        if a["node"] in gone:
            continue
        for b in order[i + 1:]:
            if b["node"] in gone or (a.get("placed_by", "").startswith("you") and b.get("placed_by", "").startswith("you")):
                continue
            (a0, a1), (b0, b1) = yr[a["node"]], yr[b["node"]]
            if min(a1, b1) - max(a0, b0) < 0.05:
                continue                                   # stacked (a monitor on a desk)
            A, Bp = fp[a["node"]], fp[b["node"]]
            inter = A.intersection(Bp).area
            if inter < 1e-4:
                continue
            frac = inter / max(min(A.area, Bp.area), 1e-6)
            same = a["label"] == b["label"] or any(a["label"] in g and b["label"] in g for g in B.SAME_KIND)
            if same and frac > 0.4:
                va, vb = A.area * (a1 - a0), Bp.area * (b1 - b0)
                if min(va, vb) < 0.25 * max(va, vb):     # a part of the bigger one (a bookcase's bottom board)
                    loser = b if vb < va else a
                else:
                    loser = b if (a.get("agreement") or 0) >= (b.get("agreement") or 0) else a
                if loser.get("placed_by", "").startswith("you"):
                    continue
                gone.add(loser["node"])
                if loser is a:
                    break
                continue
            if b.get("placed_by", "").startswith("you") or frac < 0.05:
                continue
            ax0, az0, ax1, az1 = A.bounds
            bx0, bz0, bx1, bz1 = Bp.bounds
            for dx, dz in sorted([(ax1 - bx0, 0), (ax0 - bx1, 0), (0, az1 - bz0), (0, az0 - bz1)], key=lambda d: abs(d[0]) + abs(d[1])):
                if abs(dx) + abs(dz) > max_slide:
                    break
                B2 = affinity.translate(Bp, dx * 1.05, dz * 1.05)
                if room_poly.buffer(0.02).contains(B2):
                    mesh[b["node"]].apply_translation([dx * 1.05, 0, dz * 1.05])
                    fp[b["node"]] = B2
                    b["center"] = [b["center"][0] + dx * 1.05, b["center"][1], b["center"][2] + dz * 1.05]
                    moved += 1
                    break
    if gone or moved:
        print(f"[build] overlaps: {len(gone)} duplicates removed, {moved} objects nudged apart", flush=True)
    return [it for it in items if it[0] not in gone], [o for o in objs if o["node"] not in gone]


def _best_crop(o, understand):
    v = (o.get("best_views") or [None])[0]
    if not v:
        return None, None
    return Image.open(os.path.join(understand, v["file"])).convert("RGBA"), v["frame"]


def _textured(mesh, img, rough=0.6):
    import io
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    buf.seek(0)
    mesh.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.open(buf), roughnessFactor=rough, metallicFactor=0.0))
    return mesh


def panel_mesh(o, understand, cam_xz):
    """A picture, mirror or board: a thin box along its measured footprint, its face textured with the object's own
    pixels from the video, facing the side the camera saw it from."""
    from shapely.geometry import MultiPoint
    crop, _ = _best_crop(o, understand)
    fp = np.array(o.get("footprint") or [])
    if crop is None or len(fp) < 3:
        return None
    rect = np.array(MultiPoint([tuple(p) for p in fp]).minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
    long_, short = (e1, e2) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, e1)
    W = max(float(np.linalg.norm(long_)), 0.08)
    D = float(np.clip(np.linalg.norm(short), 0.015, 0.05))
    H = max(float(o["size"][1]), 0.08)
    x = long_ / np.linalg.norm(long_)
    n = np.array([-x[1], x[0]])
    c = rect.mean(0)
    if cam_xz is not None and np.dot(cam_xz - c, n) < 0:
        n, x = -n, -x                                   # face the camera; keep the picture the right way round
    a = np.asarray(crop)
    ys, xs = np.nonzero(a[..., 3] > 127)
    if len(ys) < 50:
        return None
    pic = Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1, :3]).resize((512, max(32, int(512 * H / W))))
    box = trimesh.creation.box(extents=[W, H, D])
    uv = np.zeros((len(box.vertices), 2))
    uv[:, 0] = (box.vertices[:, 0] / W) + 0.5
    uv[:, 1] = (box.vertices[:, 1] / H) + 0.5
    box.visual = trimesh.visual.TextureVisuals(uv=uv)
    box = _textured(box, pic, rough=0.35 if o["label"] == "mirror" else 0.6)
    M = np.eye(4)
    M[:3, 0] = [x[0], 0, x[1]]
    M[:3, 1] = [0, 1, 0]
    M[:3, 2] = [n[0], 0, n[1]]
    M[:3, 3] = [c[0], o["center"][1], c[1]]
    box.apply_transform(M)
    return box


def lathe_mesh(o, understand, segments=32):
    """A vase, cup or bottle: turned from its silhouette in the video (half-width per row), at its measured height and
    width, coloured row by row from the same pixels."""
    crop, _ = _best_crop(o, understand)
    if crop is None:
        return None
    a = np.asarray(crop)
    m = a[..., 3] > 127
    rows = np.nonzero(m.any(1))[0]
    if len(rows) < 8:
        return None
    m, rgb = m[rows.min():rows.max() + 1], a[rows.min():rows.max() + 1, :, :3]
    n = 24
    idx = np.linspace(0, len(m) - 1, n).astype(int)
    width = np.array([m[i].sum() for i in idx], float)
    width = np.convolve(np.pad(width, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    R = max(o["size"][0], o["size"][2]) / 2
    # the silhouette's own proportions set the height: small things' measured heights are the least reliable number
    H = float(np.clip(2 * R * len(m) / max(width.max(), 1), 0.5 * o["size"][1], 2.5 * o["size"][1]))
    r = np.maximum(width / max(width.max(), 1) * R, 0.004)
    y = H * (1 - idx / max(len(m) - 1, 1))                                  # image rows run top down
    th = np.linspace(0, 2 * np.pi, segments + 1)
    V, UV = [], []
    for i in range(n):
        for j, t in enumerate(th):
            V.append([r[i] * np.cos(t), y[i], r[i] * np.sin(t)])
            UV.append([j / segments, 1 - i / (n - 1)])
    F = []
    for i in range(n - 1):
        for j in range(segments):
            p, q = i * (segments + 1) + j, (i + 1) * (segments + 1) + j
            F += [[p, p + 1, q], [p + 1, q + 1, q]]
    base = len(V)
    V.append([0, y[-1], 0])
    UV.append([0.5, 0.0])
    for j in range(segments):
        F.append([base, (n - 1) * (segments + 1) + j, (n - 1) * (segments + 1) + j + 1])
    mesh = trimesh.Trimesh(np.array(V), np.array(F), process=False)
    strip = np.zeros((n, 4, 3), np.uint8)
    for k, i in enumerate(idx):
        px = rgb[i][m[i]]
        strip[k] = np.median(px, 0) if len(px) else [200, 200, 200]
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.array(UV))
    mesh = _textured(mesh, Image.fromarray(strip).resize((16, 256), Image.BILINEAR), rough=0.3)
    mesh.apply_translation([o["center"][0], o["center"][1] - H / 2, o["center"][2]])
    return mesh


RUN = {"cabinet", "counter", "kitchen cabinet", "drawer"}


def _crop_colour(o, understand):
    crop, _ = _best_crop(o, understand)
    if crop is None:
        return None
    a = np.asarray(crop)
    px = a[..., :3][a[..., 3] > 127]
    return np.median(px, 0) / 255 if len(px) > 50 else None


def kitchen_runs(objs):
    """Fitted runs: cabinets and counters standing side by side (base units on the floor, wall units above 1.2 m) are
    one built-in piece, not separate boxes. Returns [(kind, members)] for groups of 2+ (or any counter)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    out = []
    for kind in ("base", "wall"):
        mem = []
        for o in objs:
            if o["label"] not in RUN or len(o.get("footprint") or []) < 3:
                continue
            bottom = o["center"][1] - o["size"][1] / 2
            top = o["center"][1] + o["size"][1] / 2
            if (kind == "base" and top < 1.2 and (bottom < 0.25 or o["label"] == "counter")) or \
                    (kind == "wall" and bottom > 1.2 and o["label"] != "counter"):
                mem.append((o, Polygon(o["footprint"]).buffer(0)))
        groups = []
        for o, P in mem:
            hit = [g for g in groups if g[1].distance(P) < 0.2]
            merged = ([o], P)
            for g in hit:
                groups.remove(g)
                merged = (merged[0] + g[0], unary_union([merged[1], g[1]]))
            groups.append(merged)
        # a base run is a kitchen only with a worktop in it (desk pedestals side by side are not one unit)
        out += [(kind, g[0]) for g in groups if any(x["label"] == "counter" for x in g[0]) or
                (kind == "wall" and len(g[0]) >= 2)]
    return out


def run_mesh(kind, members, understand, room_c=None):
    """One fitted unit over the members' joint footprint: base runs get a dark plinth, the carcass in the cabinets'
    colour from the video and a worktop with a 2 cm overhang in the counter's colour; wall runs are a carcass between
    their lowest bottom and highest top."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    P = unary_union([Polygon(o["footprint"]).buffer(0.06, join_style=2) for o in members]).buffer(-0.04, join_style=2)
    if P.geom_type != "Polygon":
        P = max(P.geoms, key=lambda g: g.area)
    # a straight unit along the run's long axis at standard depth, its back on the side away from the room
    R4 = np.array(P.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = R4[1] - R4[0], R4[2] - R4[1]
    ax, cr = (e1, e2) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, e1)
    L, u = float(np.linalg.norm(ax)), ax / np.linalg.norm(ax)
    nrm = cr / max(np.linalg.norm(cr), 1e-9)
    c = R4.mean(0)
    if room_c is not None and np.dot(np.asarray(room_c) - c, nrm) > 0:
        nrm = -nrm                                    # nrm points to the back (wall side)
    depth = 0.6 if kind == "base" else 0.35
    back = c + nrm * np.linalg.norm(cr) / 2
    front = back - nrm * depth
    P = Polygon([back - u * L / 2, back + u * L / 2, front + u * L / 2, front - u * L / 2])
    cols = [c for c in (_crop_colour(o, understand) for o in members if o["label"] != "counter") if c is not None]
    body = np.median(cols, 0) if cols else np.array([0.85, 0.85, 0.83])
    parts = []

    def prism(poly, y0, y1, rgb, rough):
        m = trimesh.creation.extrude_polygon(poly, y1 - y0)
        m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))   # extrude along +Y
        m.apply_translation([0, y0, 0])
        return PL.with_material(m, PL.pbr(np.clip(rgb, 0, 1).tolist(), rough))

    flip = lambda poly: Polygon(np.c_[np.array(poly.exterior.coords)[:, 0], -np.array(poly.exterior.coords)[:, 1]])  # noqa: E731
    if kind == "base":
        counter = [o for o in members if o["label"] == "counter"]
        top_y = max(o["center"][1] + o["size"][1] / 2 for o in members)
        top_y = float(np.clip(top_y, 0.8, 0.95))
        wc = _crop_colour(counter[0], understand) if counter else None
        wtop = wc if wc is not None else np.clip(body * 0.6 + 0.35, 0, 1)
        parts.append(prism(flip(P.buffer(-0.06, join_style=2)), 0.0, 0.1, [0.12, 0.12, 0.12], 0.6))
        parts.append(prism(flip(P), 0.1, top_y - 0.04, body, 0.45))
        parts.append(prism(flip(P.buffer(0.02, join_style=2)), top_y - 0.04, top_y, wtop, 0.3))
    else:
        y0 = float(np.median([o["center"][1] - o["size"][1] / 2 for o in members]))
        y1 = float(np.median([o["center"][1] + o["size"][1] / 2 for o in members]))
        parts.append(prism(flip(P), y0, y1, body, 0.45))
    return trimesh.util.concatenate(parts), P


def match_colour(mesh, ref):
    """TRELLIS.2 drifts colours away from its reference (a grey sofa comes out near-black, pale pine turns orange). Shift
    the texture in Lab so its colour statistics (sampled where the UVs actually point) match the reference's object
    pixels. Lightness is matched only when the reference shows enough of the object (a white chair on a white backdrop
    leaves only its shading). Returns the Lab mean shift applied (for the log)."""
    import cv2
    mat = getattr(mesh.visual, "material", None)
    tex = getattr(mat, "baseColorTexture", None)
    uv = getattr(mesh.visual, "uv", None)
    if tex is None or uv is None or not len(uv):
        return None
    r = np.asarray(ref.convert("RGB").resize((512, 512)))
    if ref.mode == "RGBA":                  # cut out by BiRefNet: floor shadows on the backdrop don't count
        fg = np.asarray(ref.getchannel("A").resize((512, 512))) > 200
    else:
        fg = r.min(axis=2) < 235
    if fg.mean() < 0.03:
        return None
    ref_lab = cv2.cvtColor(r, cv2.COLOR_RGB2LAB).reshape(-1, 3)[fg.reshape(-1)].astype(np.float32)
    t = np.asarray(tex.convert("RGB"))
    H, W = t.shape[:2]
    u = np.clip((uv[:, 0] % 1.0) * (W - 1), 0, W - 1).astype(int)
    v = np.clip((1 - uv[:, 1] % 1.0) * (H - 1), 0, H - 1).astype(int)
    lab = cv2.cvtColor(t, cv2.COLOR_RGB2LAB).astype(np.float32)
    used = lab[v, u]
    out = lab.copy()
    shift = []
    for c in range(3):
        if c == 0 and fg.mean() < 0.12:
            shift.append(0.0)
            continue
        mt, mr = float(np.median(used[:, c])), float(np.median(ref_lab[:, c]))
        st, sr = float(used[:, c].std()) + 1e-3, float(ref_lab[:, c].std()) + 1e-3
        k = float(np.clip(sr / st, 0.7, 1.4) if c == 0 else np.clip(sr / st, 0.8, 1.25))
        out[..., c] = (lab[..., c] - mt) * k + mr
        shift.append(mr - mt)
    from PIL import Image as _I
    mat.baseColorTexture = _I.fromarray(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB))
    return [round(x, 1) for x in shift]


def flatten_planes(mesh, label):
    """Crisp finish where real objects are flat: snap a desk/shelf top (and a screen or board face) onto one plane.
    Generators leave these surfaces gently lumpy, which reads as a melted, cheap look. Canonical asset: Y up, +Z front."""
    if label not in FLAT_TOP and label not in FLAT_FRONT:
        return mesh
    V = np.asarray(mesh.vertices).copy()
    n = np.asarray(mesh.vertex_normals)
    ext = np.ptp(V, 0)
    if label in FLAT_TOP:
        top = V[:, 1].max()
        sel = (V[:, 1] > top - 0.04 * ext[1]) & (n[:, 1] > 0.8)
        if sel.sum() > 30:
            V[sel, 1] = np.median(V[sel, 1])
    if label in FLAT_FRONT:
        front = V[:, 2].max()
        sel = (V[:, 2] > front - 0.06 * max(ext[2], 1e-3)) & (n[:, 2] > 0.8)
        if sel.sum() > 30:
            V[sel, 2] = np.median(V[sel, 2])
    out = mesh.copy()
    out.vertices = V
    return out


SEAT = {"chair", "armchair", "stool", "sofa", "bean bag", "ottoman"}


STORAGE = {"shelf", "bookshelf", "cabinet", "wardrobe", "dresser", "drawer", "refrigerator"}


def stand_storage(objs):
    """A bookcase or cabinet whose box starts a little above the floor stands on it: its plinth and bottom shelf
    hide behind the things in front (a 1.6 m bookcase measured from 0.21 m up). Tall pieces only, so wall shelves
    and wall cabinets keep their height. Returns the objects it moved."""
    moved = []
    for o in objs:
        bottom, top = o["center"][1] - o["size"][1] / 2, o["center"][1] + o["size"][1] / 2
        if o["label"] in STORAGE and 0.05 < bottom < 0.6 and top - bottom > 0.8 and not o.get("locked"):
            o["center"][1], o["size"][1], o["support"] = top / 2, top, "floor"
            moved.append(o)
    return moved


def ground_floaters(objs, all_objs):
    """Put real things the depth lifted back on what holds them. A seat seen only as a backrest over a table, or a
    counter seen as its worktop, comes out ~0.7 m up: it stands on the floor, at the height of the same seats already there. A small thing over a
    cabinet or table sits on that top. Returns the objects it moved."""
    moved = []
    def box(o):
        c, s = np.asarray(o["center"]), np.asarray(o["size"])
        return c - s / 2, c + s / 2
    for o in objs:
        lo, hi = box(o)
        if o["label"] in SEAT or o["label"] == "counter":
            same = [s["size"][1] for s in all_objs if s["label"] == o["label"] and s.get("support") == "floor"]
            # a counter seen as its worktop: the carcass under it reaches the floor
            h = float(hi[1]) if o["label"] == "counter" else float(np.median(same)) if same else float(o["size"][1])
            o["center"][1], o["size"][1], o["support"] = h / 2, h, "floor"
            moved.append(o)
            continue
        under = []
        for s in all_objs:
            if s is o or s.get("support") not in ("floor",) or s["label"] in FLAT:
                continue
            slo, shi = box(s)
            if slo[0] - 0.15 < o["center"][0] < shi[0] + 0.15 and slo[2] - 0.15 < o["center"][2] < shi[2] + 0.15 \
                    and shi[1] < lo[1] and lo[1] - shi[1] < 0.7 and max(o["size"]) < 0.8:
                under.append((shi[1], s))
        if under:
            top, s = max(under, key=lambda u: u[0])
            o["center"][1] = top + o["size"][1] / 2
            o["support"], o["support_top"] = s["id"], top
            moved.append(o)
    return moved


HUNG = {"light", "fan", "curtain", "air conditioner", "television", "clock", "mirror", "whiteboard", "painting",
        "picture frame", "poster", "monitor"}


def settle(items, objs_out):
    """Nothing hangs in the air: each free-standing object drops straight down onto the highest built surface under
    it (or the floor). Its support may have been built at a different height than the plan said (a template top, a
    generated cabinet), or not built at all. Lowest first, so a vase lands on a table that already landed. Wall-hung
    things (pictures, ledges, wall cabinets, lights) stay where the video put them. Returns how many moved."""
    def heights(pm, pts, below):
        """Highest surface of mesh pm straight under each (x, z), no higher than `below` (numpy, no rtree)."""
        tri = pm.triangles
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        out = -np.inf
        for x, z in pts:
            v0, v1 = b[:, [0, 2]] - a[:, [0, 2]], c[:, [0, 2]] - a[:, [0, 2]]
            v2 = np.array([x, z]) - a[:, [0, 2]]
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            ok = np.abs(den) > 1e-12
            u = np.where(ok, (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / np.where(ok, den, 1), -1)
            w = np.where(ok, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / np.where(ok, den, 1), -1)
            inside = ok & (u >= 0) & (w >= 0) & (u + w <= 1)
            if inside.any():
                y = a[inside, 1] + u[inside] * (b[inside, 1] - a[inside, 1]) + w[inside] * (c[inside, 1] - a[inside, 1])
                y = y[y <= below]
                if len(y):
                    out = max(out, float(y.max()))
        return out

    mesh = {n: m for n, m, _ in items}
    moved = 0
    order = sorted([o for o in objs_out if o.get("node") in mesh], key=lambda o: mesh[o["node"]].bounds[0][1])
    for o in order:
        m = mesh[o["node"]]
        lo, hi = m.bounds
        if lo[1] < 0.02 or o["label"] in HUNG or o.get("placed_by", "").startswith("you") \
                or (o["label"] in TP.SHELF | TP.BOX | {"cabinet", "shelf"} and lo[1] > 0.3):
            continue
        c = (lo + hi) / 2
        ex = (hi - lo) * 0.3
        pts = [(c[0] + dx * ex[0], c[2] + dz * ex[2]) for dx, dz in ((0, 0), (-1, -1), (1, -1), (1, 1), (-1, 1))]
        best = 0.0
        for p in order:
            if p is o:
                continue
            pm = mesh[p["node"]]
            plo, phi = pm.bounds
            if phi[1] > lo[1] + 0.02 or phi[0] < lo[0] or plo[0] > hi[0] or phi[2] < lo[2] or plo[2] > hi[2]:
                continue
            best = max(best, heights(pm, pts, lo[1] + 0.01))
        drop = lo[1] - best
        if drop > 0.02:
            m.apply_translation([0, -drop, 0])
            o["center"][1] = round(float(o["center"][1] - drop), 3)
            o["bottom"] = round(float(best), 3)
            moved += 1
    return moved


def wall_segments(room):
    return [(np.array(w["a"]), np.array(w["b"])) for w in room["walls"]]


def push_off_walls(mesh, walls, cams_xz, margin=0.01):
    """Nothing goes through an observed wall: move the object back to the cameras' side of any wall it crosses."""
    V = np.asarray(mesh.vertices)[:, [0, 2]]
    moved = np.zeros(2)
    for a, b in walls:
        u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        n = np.array([-u[1], u[0]])
        side = np.sign(np.median((cams_xz - a) @ n)) or 1.0   # the cameras are on the room side
        t = (V + moved - a) @ u
        within = (t > -0.05) & (t < np.linalg.norm(b - a) + 0.05)
        if not within.any():
            continue
        s = ((V + moved - a) @ n * side)[within]
        pen = margin - s.min()
        if 0 < pen <= 0.10:                 # small corrections only: the plan is the authority, a bigger
            moved += n * side * pen          # conflict is flagged, not "fixed" by shoving the object away
    if np.any(moved):
        mesh.apply_translation([moved[0], 0, moved[1]])
    return moved


def paint(c):
    """A wall colour as paint: keep its hue (a pale yellow wall stays yellow), lift it to a clean painted albedo."""
    c = np.asarray(c, np.float64)
    lum = float(c @ [0.2126, 0.7152, 0.0722])
    grey = np.full(3, lum)
    c = grey + 0.55 * (c - grey)                  # photos exaggerate warm casts; paint is calmer
    target = float(np.clip(lum * 1.35, 0.55, 0.9))
    return np.clip(c * target / max(lum, 1e-3), 0, 1)


def room_v2(room, cols, floor_tex=None, tile=None):
    """Seen floor (textured from the video when possible), observed walls in their own paint colours (+ skirting),
    and, if a ceiling was seen, a ceiling with recessed downlights. Returns (items, lights for the viewer)."""
    import io
    from shapely.geometry import Polygon
    P = Polygon(room["floor_polygon"]).buffer(0)
    if P.geom_type != "Polygon":
        P = max(P.geoms, key=lambda g: g.area)
    v2, f2 = trimesh.creation.triangulate_polygon(P)
    floor = trimesh.Trimesh(np.c_[v2[:, 0], np.zeros(len(v2)), v2[:, 1]], f2, process=True)
    if floor.face_normals[:, 1].mean() < 0:
        floor.invert()
    if floor_tex:
        meta = json.load(open(floor_tex.replace(".jpg", ".json"))) if os.path.exists(floor_tex.replace(".jpg", ".json")) else {}
        tile = tile or meta.get("tile_m", 1.2)
        img = Image.open(floor_tex)
        img.format = "JPEG"
        floor.visual = trimesh.visual.TextureVisuals(
            uv=np.c_[floor.vertices[:, 0] / tile, -floor.vertices[:, 2] / tile],
            material=trimesh.visual.material.PBRMaterial(baseColorTexture=img, roughnessFactor=0.92, metallicFactor=0.0))
        out = [("room_floor", floor, "floor")]
    else:
        out = [("room_floor", PL.with_material(floor, PL.pbr(PL.polish_colour(cols["floor"], "floor"), 0.7)), "floor")]
    walls, skirt, wall_uv = [], [], []
    th = 0.08
    c_room = np.array(P.centroid.coords[0])
    nW = max(1, len(room["walls"]))
    for i, w in enumerate(room["walls"]):
        a, b = np.array(w["a"]), np.array(w["b"])
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        if (c_room - a) @ n < 0:
            n = -n                                    # n points into the room
        mid = (a + b) / 2 - n * th / 2                # the observed surface is the slab's inner face
        box = trimesh.creation.box(extents=[L, w["height"], th])
        R = trimesh.transformations.rotation_matrix(-np.arctan2(u[1], u[0]), [0, 1, 0])
        box.apply_transform(R)
        box.apply_translation([mid[0], w["height"] / 2, mid[1]])
        walls.append(box)
        wall_uv.append(np.tile([(i + 0.5) / nW, 0.5], (len(box.vertices), 1)))
        sk = trimesh.creation.box(extents=[L, 0.08, 0.012])
        sk.apply_transform(R)
        c = (a + b) / 2 + n * 0.006
        sk.apply_translation([c[0], 0.04, c[1]])
        skirt.append(sk)
    if walls:
        wcs = [paint(c) for c in (cols.get("walls") or [cols["wall"]] * nW)]
        pal = np.zeros((4, 16 * nW, 3), np.uint8)       # one swatch per wall (UVs point at the middle of it)
        for i, c in enumerate(wcs):
            pal[:, 16 * i:16 * (i + 1)] = (np.clip(c, 0, 1) * 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(pal).save(buf, format="PNG")
        buf.seek(0)
        shell = trimesh.util.concatenate(walls)
        shell.visual = trimesh.visual.TextureVisuals(uv=np.concatenate(wall_uv), material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.open(buf), roughnessFactor=0.9, metallicFactor=0.0))
        out.append(("room_shell", shell, "shell"))
        out.append(("room_skirting", PL.with_material(trimesh.util.concatenate(skirt), PL.pbr([0.93, 0.93, 0.92], 0.5)), "trim"))
    lights = []
    if room.get("ceiling"):
        H = room["ceiling_height"]
        ceil = trimesh.Trimesh(np.c_[v2[:, 0], np.full(len(v2), H), v2[:, 1]], f2, process=True)
        if ceil.face_normals[:, 1].mean() > 0:
            ceil.invert()
        out.append(("room_ceiling", PL.with_material(ceil, PL.pbr([0.94, 0.94, 0.93], 0.95)), "ceiling"))
        # recessed downlights on a ~2.2 m grid inside the seen floor
        x0, z0, x1, z1 = P.bounds
        nx, nz = max(1, round((x1 - x0) / 2.2)), max(1, round((z1 - z0) / 2.2))
        discs = []
        from shapely.geometry import Point
        for ix in range(nx):
            for iz in range(nz):
                x, z = x0 + (ix + 0.5) * (x1 - x0) / nx, z0 + (iz + 0.5) * (z1 - z0) / nz
                if not P.buffer(-0.4).contains(Point(x, z)):
                    continue
                d = trimesh.creation.cylinder(radius=0.07, height=0.01, sections=24)
                d.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
                d.apply_translation([x, H - 0.006, z])
                discs.append(d)
                lights.append({"type": "downlight", "position": [round(x, 3), round(H - 0.02, 3), round(z, 3)],
                               "color": "#fff1dc", "intensity": 1.0})
        if discs:
            out.append(("room_lights", PL.with_material(trimesh.util.concatenate(discs),
                                                        PL.pbr([1, 1, 1], 0.3, 0.0, emissive=[1.0, 0.95, 0.86])), "light"))
    return out, lights


def floor_texture(understand, room, objects, ci, out_path, frames=None, T=None, cell=0.02, size_m=0.8):
    """A clean, seamless texture of the real floor. Find object-free 1 m floor squares (top-down scan + the plan),
    pick the video frame that sees one closest and most directly with nothing in between, warp that view to a true
    top-down photo (~1 mm/px), and let the image model even out light and make it tile — at its true scale."""
    import cv2
    bg = np.asarray(Image.open(os.path.join(understand, "plan_bg.png")).convert("RGB"))
    meta = json.load(open(os.path.join(understand, "plan_bg.json")))
    x0, z0 = meta["bounds"][:2]
    cell = meta.get("cell", cell)
    H, W = bg.shape[:2]
    toc = lambda xz: ((np.asarray(xz) - [x0, z0]) / cell).astype(np.int32)   # noqa: E731
    ok = np.zeros((H, W), np.uint8)
    cv2.fillPoly(ok, [toc(room["floor_polygon"]).reshape(-1, 1, 2)], 1)
    for o in objects:
        # only what stands on the floor covers it (wall pictures and things on tables don't)
        if o["label"] in ("rug",) or o["center"][1] - o["size"][1] / 2 > 0.3:
            continue
        ca, sa = np.cos(o["yaw"]), np.sin(o["yaw"])
        ux, uz = np.array([ca, sa]), np.array([-sa, ca])
        w, d = o["size"][0] / 2 + 0.25, o["size"][2] / 2 + 0.25
        c = np.array(o["center"])[[0, 2]]
        quad = [c - ux * w - uz * d, c + ux * w - uz * d, c + ux * w + uz * d, c - ux * w + uz * d]
        cv2.fillPoly(ok, [toc(quad).reshape(-1, 1, 2)], 0)
    ok &= (bg.sum(-1) > 3 * 25).astype(np.uint8)
    ii = cv2.integral(ok)
    squares = []
    for size_m in (size_m, 0.55, 0.4):        # every size: a small square near the camera beats a big one far off
        s_px = int(size_m / cell)
        if min(H, W) <= s_px:
            continue
        tot = (ii[s_px:, s_px:] - ii[:-s_px, s_px:] - ii[s_px:, :-s_px] + ii[:-s_px, :-s_px]) / (s_px * s_px)
        tmp = tot.copy()
        for _ in range(40):                               # up to 40 separate clean floor squares
            y, x = np.unravel_index(np.argmax(tmp), tmp.shape)
            if tmp[y, x] < 0.85:
                break
            squares.append((x0 + x * cell, z0 + y * cell, size_m))
            tmp[max(0, y - s_px):y + s_px, max(0, x - s_px):x + s_px] = 0
    if not squares:
        raise RuntimeError("no clean floor square in the scan")
    best = None
    if frames is not None and T is not None:
        Tinv = np.linalg.inv(T)
        depth = G.load_depth(os.path.dirname(frames[0]["path"]).rsplit("/images", 1)[0]) if frames else {}
        # a smaller square in the middle of a clean one often fits a frame the whole one doesn't
        subs = [(sx + (q - s) / 2, sz + (q - s) / 2, s) for (sx, sz, q) in squares
                for s in sorted({q, min(q, 0.5), min(q, 0.35)}, reverse=True)]
        for (sx, sz, sm) in subs:
            Cw = np.array([[sx, 0, sz], [sx + sm, 0, sz], [sx + sm, 0, sz + sm], [sx, 0, sz + sm]])
            Cr = G.apply(Tinv, Cw)
            mid = Cr.mean(0)
            for fr in frames:
                w2c = np.linalg.inv(fr["c2w"])
                pc = Cr @ w2c[:3, :3].T + w2c[:3, 3]
                if (pc[:, 2] < 0.2).any():
                    continue
                uv = (pc @ fr["K"].T)[:, :2] / pc[:, 2:3]
                iw, ih = 2 * fr["K"][0, 2], 2 * fr["K"][1, 2]
                if not ((uv[:, 0] > 0.02 * iw) & (uv[:, 0] < 0.98 * iw) & (uv[:, 1] > 0.02 * ih) & (uv[:, 1] < 0.98 * ih)).all():
                    continue
                if fr["name"] in depth:                   # nothing standing between the camera and the square
                    d, _ = depth[fr["name"]]
                    blocked = False
                    for q in np.vstack([mid, 0.9 * Cr + 0.1 * mid]):    # its middle and (just inside) its corners
                        pm = w2c[:3, :3] @ q + w2c[:3, 3]
                        u, v = (fr["K"] @ pm)[:2] / pm[2]
                        dz = d[int(np.clip(v / ih * d.shape[0], 0, d.shape[0] - 1)), int(np.clip(u / iw * d.shape[1], 0, d.shape[1] - 1))]
                        blocked |= bool(dz < 0.9 * pm[2])
                    if blocked:
                        continue
                area = cv2.contourArea(uv.astype(np.float32))
                if area >= 96 * 96 and (best is None or sm / np.sqrt(area) < best[3] / np.sqrt(best[0])):  # finest mm/px
                    best = (area, fr, uv, sm)
    # enough detail: >= 96 px across and <= 5 mm per pixel. The top-down scan (~2 cm/px, 20-40 px of floor) is never
    # used: the image model turns that into an invented pattern
    if best is None or best[0] < 96 * 96 or best[3] / np.sqrt(best[0]) > 0.005:
        raise RuntimeError(f"no video frame sees a clean floor square up close ({len(squares)} clean squares, "
                           f"best {np.sqrt(best[0]) if best else 0:.0f} px across)")
    _, fr, uv, size_m = best
    img = np.asarray(Image.open(fr["path"]).convert("RGB"))
    M = cv2.getPerspectiveTransform(uv.astype(np.float32), np.float32([[0, 0], [1023, 0], [1023, 1023], [0, 1023]]))
    patch = Image.fromarray(cv2.warpPerspective(img, M, (1024, 1024), flags=cv2.INTER_CUBIC))
    src = f"video frame {fr['name']} (rectified, {np.sqrt(best[0]):.0f} px across)"
    patch.save(out_path.replace(".jpg", "_src.jpg"), quality=90)
    tex = ci(patch.convert("RGBA"), "floor", seed=3, prompt_override=FLOOR_PROMPT, size=1024)
    t = np.asarray(tex.convert("RGB").resize((1024, 1024), Image.LANCZOS)).astype(np.float32)
    # keep the real floor's brightness and colour (the clean-up evens the light but tends to brighten)
    # target colour: the floor as the whole walkthrough saw it (median of every floor cell of the top-down scan),
    # not the one frame the patch came from (auto-exposure makes single frames brighter or darker)
    floor_px = bg[ok > 0].astype(np.float32)
    lin = lambda x: (x / 255.0) ** 2.2   # noqa: E731
    target = np.median(lin(floor_px), 0) if len(floor_px) > 500 else np.median(lin(np.asarray(patch.convert("RGB")).astype(np.float32)).reshape(-1, 3), 0)
    gain = target / np.maximum(np.median(lin(t).reshape(-1, 3), 0), 1e-4)
    t = (np.clip(lin(t) * np.clip(gain, 0.4, 1.6), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    # the texture must look like this floor: no more colour spread than the rectified photo of it (a plain
    # concrete floor must not come back as a mosaic carpet)
    lab = lambda im: cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)  # noqa: E731
    ps, ts = lab(np.asarray(patch.convert("RGB").resize((256, 256)))), lab(np.asarray(Image.fromarray(t).resize((256, 256))))
    spread = lambda L: float(np.mean(np.percentile(L, 90, 0)[1:] - np.percentile(L, 10, 0)[1:]))  # noqa: E731
    if spread(ts) > 1.6 * spread(ps) + 6:
        raise RuntimeError(f"texture invents colours the floor doesn't have (spread {spread(ts):.0f} vs {spread(ps):.0f})")
    # seamless by construction: a 2x2 mirrored tile (the edges always meet their own reflection)
    seamless = np.vstack([np.hstack([t, t[:, ::-1]]), np.hstack([t[::-1], t[::-1, ::-1]])])
    Image.fromarray(seamless).resize((1536, 1536), Image.LANCZOS).save(out_path, quality=90)
    json.dump({"tile_m": 2 * size_m, "source": src}, open(out_path.replace(".jpg", ".json"), "w"))
    print(f"  floor texture from a clean {size_m:.1f} m floor square — {src}", flush=True)


def room_colours(frames, T, room):
    """Median lit colour of the seen floor and the observed walls (exact visibility via the baker)."""
    from texture import TextureBaker
    from shapely.geometry import Polygon
    P = Polygon(room["floor_polygon"]).buffer(0)
    if P.geom_type != "Polygon":
        P = max(P.geoms, key=lambda g: g.area)
    v2, f2 = trimesh.creation.triangulate_polygon(P)
    floor = trimesh.Trimesh(np.c_[v2[:, 0], np.zeros(len(v2)), v2[:, 1]], f2, process=True)
    if floor.face_normals[:, 1].mean() < 0:
        floor.invert()
    v, f = trimesh.remesh.subdivide_to_size(floor.vertices, floor.faces, max_edge=0.15, max_iter=10)
    items = [("floor", trimesh.Trimesh(v, f, process=True), "shell")]
    for i, w in enumerate(room["walls"]):
        a, b = np.array(w["a"]), np.array(w["b"])
        V = np.array([[a[0], 0.3, a[1]], [b[0], 0.3, b[1]], [b[0], w["height"] - 0.2, b[1]], [a[0], w["height"] - 0.2, a[1]]])
        m = trimesh.Trimesh(V, [[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]], process=False)
        v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=0.15, max_iter=10)
        items.append((f"wall{i}", trimesh.Trimesh(v, f, process=True), "panel"))
    baked = TextureBaker(frames, T).bake(items, {}, gain="auto")

    def lit_median(m):
        img = np.asarray(m.visual.material.baseColorTexture.convert("RGB"), np.float32) / 255
        uv = m.visual.uv[m.faces].mean(1)
        H, W = img.shape[:2]
        c = img[np.clip(((1 - uv[:, 1]) * (H - 1)).astype(int), 0, H - 1), np.clip((uv[:, 0] * (W - 1)).astype(int), 0, W - 1)]
        seen = c.max(1) > 0.02                # the baker leaves what no frame saw black
        if seen.mean() < 0.05:
            return None
        c = c[seen]
        lum = c @ [0.2126, 0.7152, 0.0722]
        return np.median(c[lum >= np.percentile(lum, 50)], 0)
    floor_c = lit_median(baked["floor"][0])
    cols = {"floor": floor_c if floor_c is not None else np.array([0.8, 0.8, 0.78]),
            "ceiling": np.array([0.93, 0.93, 0.92])}
    ws = [lit_median(baked[f"wall{i}"][0]) for i in range(len(room["walls"]))]
    seen_ws = [w for w in ws if w is not None]
    cols["wall"] = np.median(seen_ws, 0) if seen_ws else np.array([0.85, 0.85, 0.84])
    # a wall no frame saw (added to close the room) takes the seen walls' colour, not black
    cols["walls"] = [w if w is not None else cols["wall"] for w in ws]
    return cols



def verify_image(mesh, o, views, fby, T, agree, out, lookdev):
    """Live view: the look-dev sheet above the placed asset's outline drawn into two of its video frames."""
    import cv2
    from PIL import ImageDraw
    Tinv = np.linalg.inv(T)
    tiles = []
    for n in views.names[:2]:
        fr = fby[n]
        im = np.asarray(Image.open(fr["path"]).convert("RGB")).copy()
        w2c = np.linalg.inv(fr["c2w"])
        V = G.apply(Tinv, np.asarray(mesh.vertices)[::max(1, len(mesh.vertices) // 20000)])
        pc = V @ w2c[:3, :3].T + w2c[:3, 3]
        ok = pc[:, 2] > 0.05
        uv = (pc[ok] @ fr["K"].T)[:, :2] / pc[ok][:, 2:3]
        m = np.zeros(im.shape[:2], np.uint8)
        q = uv.astype(int)
        q = q[(q[:, 0] >= 0) & (q[:, 0] < im.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < im.shape[0])]
        m[q[:, 1], q[:, 0]] = 255
        m = cv2.morphologyEx(cv2.dilate(m, np.ones((9, 9), np.uint8)), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cnts, -1, (40, 220, 90), 4)
        t = Image.fromarray(im)
        t.thumbnail((640, 360))
        tiles.append(t)
    top = Image.open(lookdev).convert("RGB")
    top.thumbnail((1280, 320))
    S = Image.new("RGB", (1280, 320 + 360), "white")
    S.paste(top, (0, 0))
    for i, t in enumerate(tiles):
        S.paste(t, (640 * i, 320))
    ImageDraw.Draw(S).text((10, 330), f"{o['label']}: agreement with the video {agree:.2f}", fill=(255, 255, 0))
    S.save(out, quality=85)



def hero_render(scene, poly, size=(720, 1152)):
    """An angled overview of the whole space (the card thumbnail): from a raised corner, looking at the middle."""
    import render as R
    open_top = trimesh.Scene()
    for n in scene.graph.nodes_geometry:
        if not n.startswith("room_ceiling"):
            M, g = scene.graph[n]
            open_top.add_geometry(scene.geometry[g], node_name=n, transform=M)
    scene = open_top
    lo, hi = poly.min(0), poly.max(0)
    c = np.array([(lo[0] + hi[0]) / 2, 0.4, (lo[1] + hi[1]) / 2])
    span = float(max(hi - lo))
    eye = c + np.array([0.55 * span, 0.85 * span + 1.5, 0.75 * span])
    return R.render(scene, R.look_at(eye, c), R.perspective(38, size[1] / size[0], 0.1, 100), size, bg=(0.93, 0.93, 0.92))



def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--processed", required=True)
    ap.add_argument("--understand", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Space")
    ap.add_argument("--preview-dir")
    # fast (default): 1 candidate per object at 512³ (~1.5 min each on the Thor); accurate: 2 candidates for big
    # pieces at 1024³ (~10 min for one big piece), thin parts at 1536³
    ap.add_argument("--seeds", type=int, default=2 if ACCURATE else 1)
    ap.add_argument("--only", help="comma-separated object ids (development)")
    ap.add_argument("--keep-clutter", action="store_true", help="also build loose items (bags, cups, cables...)")
    ap.add_argument("--no-library", action="store_true", help="generate every asset; don't reuse or keep (A/B tests)")
    a = ap.parse_args()
    t0 = time.time()
    for d in ("raw", "clean", "lookdev"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    graph = json.load(open(os.path.join(a.understand, "scene_graph.json")))
    T = np.array(graph["world_from_vggt"])
    _, frames = G.load_dataset(a.processed)
    fby = {f["name"]: f for f in frames}
    room = graph["room"]
    cams_xz = G.apply(T, np.array([f["c2w"][:3, 3] for f in frames]))[:, [0, 2]]
    walls = wall_segments(room)

    tidy = not a.keep_clutter
    def loose(o):          # a ceiling fan is a fixture, not clutter
        return o["label"] in TIDY and not (o["label"] == "fan" and o["center"][1] > 1.8)
    left_out = sorted({o["label"] for o in graph["objects"] if tidy and loose(o)
                       and not (o.get("locked") or o.get("added") or o.get("edited"))})
    objs = [o for o in graph["objects"] if o["label"] not in SKIP and (not a.only or o["id"] in a.only.split(","))
            and not (tidy and loose(o) and not (o.get("locked") or o.get("added") or o.get("edited")))]
    if left_out:
        print(f"[build] tidy build: leaving out loose {', '.join(left_out)} (still in the plan)", flush=True)
    WALL_OK = {"television", "whiteboard", "picture frame", "clock", "shelf", "light", "monitor", "air conditioner",
               "mirror", "painting", "fan", "lamp", "curtain", "cabinet"}   # cabinet: kitchen wall units hang high
    stood = stand_storage(objs)
    if stood:
        print(f"[build] standing on the floor: {', '.join(o['id'] + ' ' + o['label'] for o in stood)}", flush=True)
    floating = [o for o in objs if o.get("support") in ("air", "wall") and o["label"] not in WALL_OK
                and o["center"][1] - o["size"][1] / 2 > 0.5 and not (o.get("locked") or o.get("added"))]
    grounded = ground_floaters(floating, graph["objects"])
    if grounded:      # real things the depth lifted: back on the floor or the top they stand on
        print(f"[build] put back on their support: "
              f"{', '.join(o['id'] + ' ' + o['label'] + ' -> ' + o['support'] for o in grounded)}", flush=True)
        floating = [o for o in floating if o not in grounded]
    if floating:      # nothing under it and not a wall fixture: a decal on the wall or a reflection, not a thing
        print(f"[build] not built (hovering with no support — a wall decal or reflection): "
              f"{', '.join(o['id'] + ' ' + o['label'] for o in floating)}", flush=True)
        objs = [o for o in objs if o not in floating]
    rugs = [o for o in objs if o["label"] in FLAT]
    fixtures = [o for o in objs if o["label"] == "light"]
    direct = [o for o in objs if (o["label"] in PANEL or o["label"] in LATHE) and o.get("best_views")]
    runs = kitchen_runs([o for o in objs if o not in direct])
    in_run = [o for _, mem in runs for o in mem]
    # furniture built from code (gen/templates.py): bookcases, shelves, rectangular tables, cabinets seen head-on
    templated = {}
    if TP.ENABLED and not ACCURATE:
        for o in objs:
            if o in direct or o in in_run or o["label"] not in TP.LABELS or not o.get("best_views") or o.get("added"):
                continue
            crop, fname = _best_crop(o, a.understand)
            fr = fby.get(fname)
            cam = G.apply(T, fr["c2w"][None, :3, 3])[0, [0, 2]] if fr is not None else None
            try:
                m = TP.choose(o, crop, cam)
            except Exception as e:  # noqa: BLE001 — generate it instead
                print(f"  ({o['id']} {o['label']}: no template — {str(e)[:100]})", flush=True)
                m = None
            if m is not None:
                templated[o["id"]] = m
    gen_objs = [o for o in objs if o["label"] not in FLAT and o["label"] != "light" and o not in direct
                and o not in in_run and o["id"] not in templated]
    if templated:
        print(f"[build] built from templates, no generation ({len(templated)}): "
              + ", ".join(f"{i} {next(o['label'] for o in objs if o['id'] == i)}" for i in templated), flush=True)
    if runs:
        print(f"[build] {len(runs)} fitted runs (counters and cabinets built as one piece): "
              + "; ".join(f"{k}: {' '.join(o['id'] for o in m)}" for k, m in runs), flush=True)
    judge = PL.Judge()
    rep = share_groups(gen_objs, a.understand, judge)
    ids = {o["id"] for o in gen_objs}
    for o in gen_objs:
        src = o.get("copy_of")
        if src in ids:                              # duplicated in the layout editor: the same asset as its source
            rep[o["id"]] = rep.get(src, src)
        rep.setdefault(o["id"], o["id"])           # hand-added objects (no video crops) are their own asset
    reps = [o for o in gen_objs if rep[o["id"]] == o["id"]]
    print(f"[build] {len(gen_objs)} objects to place, {len(reps)} distinct assets to generate "
          f"({len(gen_objs) - len(reps)} share an identical object's asset), {len(rugs)} rugs, "
          f"{len(direct)} pictures and round decor built straight from the video", flush=True)
    n_steps = len(reps) * 2 + len(gen_objs) + 2
    step = 0

    # an object relabelled in the layout editor needs a new reference and asset (cached ones show the old thing)
    for o in reps + rugs:
        tag = os.path.join(a.out, "clean", f"{o['id']}.json")
        prev = json.load(open(tag)).get("label") if os.path.exists(tag) else None
        if prev is not None and prev != o["label"]:
            for f in [os.path.join(a.out, "clean", f"{o['id']}.png")] + \
                    [os.path.join(a.out, "raw", x) for x in os.listdir(os.path.join(a.out, "raw")) if x.startswith(o["id"] + "_s")]:
                try:
                    os.remove(f)
                except OSError:
                    pass
            print(f"  ({o['id']}: relabelled {prev} -> {o['label']}, regenerating)", flush=True)
        json.dump({"label": o["label"]}, open(tag, "w"))

    # reuse: an object that looks like an asset we generated before (any space) borrows its shape; it is still fitted
    # to this object's box and checked against this video, and coloured from this object's own video crop
    lib = LIB.Library() if LIB.ENABLED and not a.no_library else None
    no_reuse_p = os.path.join(a.out, "no_reuse.json")        # borrowed shapes this video rejected: generate these
    no_reuse = set(json.load(open(no_reuse_p))) if os.path.exists(no_reuse_p) else set()
    reused, fresh = {}, []
    for o in reps:
        raw = os.path.join(a.out, "raw", f"{o['id']}_s1.glb")
        if os.path.exists(raw) or not o.get("best_views") or lib is None:
            continue
        if o["id"] in no_reuse:
            fresh.append((o, LIB.crop_embedding(judge, a.understand, o)))
            continue
        emb = LIB.crop_embedding(judge, a.understand, o)
        hit = lib.find(o["label"], o["size"], emb) if lib.items else None
        if hit is None:
            fresh.append((o, emb))
            continue
        it, sim = hit
        shutil.copy(lib.files(it)[0], raw)
        crop = B.clean_crop(os.path.join(a.understand, o["best_views"][0]["file"]))
        crop.save(os.path.join(a.out, "clean", f"{o['id']}_cut.png"))
        white = Image.new("RGBA", crop.size, (255, 255, 255, 255))
        white.alpha_composite(crop)
        white.convert("RGB").save(os.path.join(a.out, "clean", f"{o['id']}.png"))
        reused[o["id"]] = (it["key"], round(sim, 3))
    if reused:
        print(f"[build] reused from the asset library ({len(reused)} of {len(reps)} assets, no generation): "
              + ", ".join(f"{k} <- {v[0]} ({v[1]})" for k, v in reused.items()), flush=True)

    # 1. clean references (one per distinct asset)
    todo = [o for o in reps + rugs if not os.path.exists(os.path.join(a.out, "clean", f"{o['id']}.png"))]
    ci = None
    if todo:
        from clean_image import CleanImager
        ci = CleanImager()
    for o in reps + rugs:
        step += 1
        dst = os.path.join(a.out, "clean", f"{o['id']}.png")
        if os.path.exists(dst):
            continue
        t = time.time()
        if not o.get("best_views"):                 # added by hand: no crop to clean — make one from its name
            img = ci(Image.new("RGBA", (768, 768), (255, 255, 255, 255)), o["label"], seed=0)
            img.save(dst)
            log_step(step, n_steps, f"{o['id']}_{o['label']}: reference from its name ({time.time() - t:.0f}s)")
            continue
        views = o["best_views"][:2] if o["label"] in HERO else o["best_views"][:1]
        shots = []
        for k, v in enumerate(views):
            crop = B.clean_crop(os.path.join(a.understand, v["file"]))
            ctxp = os.path.join(a.understand, v["file"].replace(".png", "_ctx.jpg"))
            img = ci(crop, o["label"], seed=k, context=Image.open(ctxp) if os.path.exists(ctxp) else None,
                     strict=o["label"] in PL.EMPTY_TOP)
            shots.append((judge.cleanliness(img, o["label"]), img, ctxp, crop))
            if shots[-1][0] >= 0.35:
                break                       # clean enough: a second view's shot only when the first is cluttered
        sc, img, ctxp, crop = max(shots, key=lambda s: s[0])
        img.save(dst)
        log_step(step, n_steps, f"{o['id']}_{o['label']}: clean reference ({time.time() - t:.0f}s)")
        if a.preview_dir:
            side = Image.new("RGB", (1024, 512), "white")
            src = Image.open(ctxp).convert("RGB") if os.path.exists(ctxp) else crop.convert("RGB")
            side.paste(src.resize((512, 512)), (0, 0))
            side.paste(img.convert("RGB").resize((512, 512)), (512, 0))
            side.save(os.path.join(a.preview_dir, "detect.jpg"), quality=85)
    tex_path = os.path.join(a.out, "floor_tex.jpg")
    if not os.path.exists(tex_path):
        try:
            if ci is None:
                from clean_image import CleanImager
                ci = CleanImager()
            floor_texture(a.understand, room, graph["objects"], ci, tex_path, frames=frames, T=T)
        except Exception as e:  # noqa: BLE001 — a plain floor colour is the fallback
            print(f"  (no floor texture: {str(e)[:120]})", flush=True)
    if ci is not None:
        ci.close()
        del ci

    # 2. candidates per distinct asset
    import render as R
    gen = None
    cands = {}
    for o in reps:
        step += 1
        t = time.time()
        hero = o["label"] in HERO
        ref = Image.open(os.path.join(a.out, "clean", f"{o['id']}.png"))
        out = []
        for s in range(1, (a.seeds if hero and max(o["size"]) > 1.0 else 1) + 1):   # 2 candidates for big pieces
            raw = os.path.join(a.out, "raw", f"{o['id']}_s{s}.glb")
            if not os.path.exists(raw):
                if out and time.time() - t > 300:
                    break
                gen = gen or PL.TexturedTrellis()
                try:
                    gen(ref, raw, seed=s, hero=ACCURATE and hero and max(o["size"]) > 1.2,   # 1024³: big pieces, accurate only
                        thin=ACCURATE and o["label"] in THIN)                    # 1536³ keeps thin legs/stands
                except Exception as e:  # noqa: BLE001
                    print(f"  ({o['id']}: seed {s} failed — {str(e)[:100]})", flush=True)
                    continue
            m = flatten_planes(PL.load_textured(raw), o["label"])
            cut_p = os.path.join(a.out, "clean", f"{o['id']}_cut.png")
            if not os.path.exists(cut_p):
                gen = gen or PL.TexturedTrellis()
                gen.cutout(ref).save(cut_p)
            shift = match_colour(m, Image.open(cut_p))
            if shift and s == 1:
                print(f"  ({o['id']}: colour matched to its reference, Lab shift {shift})", flush=True)
            v = R.render_views(m, n=3, size=320, elev=15, az0=-35)
            out.append({"mesh": m, "look": judge.score(ref, v), "whole": PL.integrity(m), "seed": s, "views": v})
        cands[o["id"]] = out
        log_step(step, n_steps, f"{o['id']}_{o['label']}: {len(out)} candidate(s) ({time.time() - t:.0f}s)")
    if gen is not None:
        del gen
        import torch
        torch.cuda.empty_cache()
    for o, emb in fresh:                 # newly generated: kept for the next space
        raw = os.path.join(a.out, "raw", f"{o['id']}_s1.glb")
        if os.path.exists(raw):
            lib.add(o["label"], o["size"], emb, raw, os.path.join(a.out, "clean", f"{o['id']}.png"),
                    f"{os.path.basename(os.path.dirname(a.out.rstrip('/')))}/{o['id']}")

    # 3. place every object: register each candidate against the video, keep the best agreement
    items, objs_out, report, rejected = [], [], [], []
    others_cache = {o["id"]: load_masks(a.understand, o["id"]) for o in gen_objs}
    depth_maps = G.load_depth(a.processed)
    support_top = {o["id"]: o.get("support_top") for o in gen_objs}
    for o in gen_objs:
        step += 1
        t = time.time()
        cs = cands.get(rep[o["id"]], [])
        if not cs:
            log_step(step, n_steps, f"{o['id']}_{o['label']}: no asset, left out")
            continue
        masks = others_cache[o["id"]]
        others = {}
        for f in masks:
            acc = None
            for p, mk in others_cache.items():
                if p != o["id"] and f in mk:
                    acc = mk[f] if acc is None else acc | mk[f]
            if acc is not None:
                others[f] = acc
        views = FIT.Views(fby, T, masks, others, depth=depth_maps) if masks else None
        if o.get("locked"):
            bottom = o["center"][1] - o["size"][1] / 2            # exactly where it was drawn
        else:
            bottom = 0.0 if o.get("support") == "floor" else (support_top.get(o["id"]) if o.get("support_top") is not None else None)
        best = None
        for c in cs:
            M, agree, info = FIT.register(c["mesh"], o, views, bottom=bottom,
                                          free_yaw=o["label"] not in LAYOUT_SQUARE, locked=bool(o.get("locked")))
            score = (agree if agree is not None else 0.0) + 0.15 * c["look"] - (0.3 if c["whole"] < 0.95 else 0)
            if best is None or score > best[0]:
                best = (score, M, agree, info, c)
        _, M, agree, info, c = best
        if agree is not None and agree < REJECT and not o.get("locked"):
            rejected.append({"id": o["id"], "label": o["label"], "agreement": round(agree, 3)})
            if rep[o["id"]] in reused:      # the borrowed shape doesn't fit this object: generate its own (below)
                rejected[-1]["reused"] = reused[rep[o["id"]]][0]
                no_reuse.add(rep[o["id"]])
                json.dump(sorted(no_reuse), open(no_reuse_p, "w"))
                for f in (os.path.join(a.out, "raw", f"{rep[o['id']]}_s1.glb"),
                          os.path.join(a.out, "clean", f"{rep[o['id']]}.png")):
                    if os.path.exists(f):
                        os.remove(f)
            log_step(step, n_steps, f"{o['id']}_{o['label']}: rejected — the video disagrees (agreement {agree:.2f})")
            continue
        mesh = c["mesh"].copy()
        if not c.get("polished"):
            ref = Image.open(os.path.join(a.out, "clean", f"{rep[o['id']]}.png"))
            PL.polish_texture(c["mesh"], ref, c["views"])
            c["polished"] = True
            mesh = c["mesh"].copy()
        mesh.apply_transform(M)
        moved = np.zeros(2) if o.get("locked") else push_off_walls(mesh, walls, cams_xz)
        name = f"{o['id']}_{o['label'].replace(' ', '_')}"
        items.append((name, mesh, "object"))
        b = mesh.bounds
        from scipy.spatial import ConvexHull
        xz = np.asarray(mesh.vertices)[::max(1, len(mesh.vertices) // 4000)][:, [0, 2]]
        hull = xz[ConvexHull(xz).vertices].tolist() if len(xz) > 3 else []
        plan_c = np.array(o["center"])
        rec = {"id": o["id"], "label": o["label"], "node": name, "method": "generated" + (" (shared)" if rep[o["id"]] != o["id"] else ""),
               "center": np.round((b[0] + b[1]) / 2, 3).tolist(), "size": np.round(b[1] - b[0], 3).tolist(),
               "yaw": round(info["yaw"], 4), "bottom": round(float(b[0][1]), 3), "footprint": np.round(hull, 3).tolist(),
               "support": o.get("support"), "static": o.get("static", False), "faces": int(len(mesh.faces)),
               "agreement": round(agree, 3) if agree is not None else None,
               "verified": bool(o.get("locked") or (agree is not None and agree >= AGREE_OK)),
               "placed_by": "you (edited plan)" if o.get("locked") else "video registration", "seed": c["seed"],
               "plan_offset_m": round(float(np.linalg.norm(((b[0] + b[1]) / 2 - plan_c)[[0, 2]])), 3),
               "wall_push_m": round(float(np.linalg.norm(moved)), 3), "fit": info, "asset": rep[o["id"]]}
        objs_out.append(rec)
        report.append(rec)
        log_step(step, n_steps, f"{name}: " + ("placed exactly as edited, " if o.get("locked") else "") +
                 (f"agreement {agree:.2f} with the video ({len(info['per_view_iou'])} views), " if agree is not None else "no video evidence, ") +
                 f"facing {info['facing'] * 90}° {info['dyaw_deg']:+.1f}°, plan offset {rec['plan_offset_m'] * 100:.0f} cm"
                 f"{'' if rec['verified'] else '  ⚠ unverified'} ({time.time() - t:.0f}s)")
        R.sheet([np.asarray(Image.open(os.path.join(a.out, "clean", f"{rep[o['id']]}.png")).convert("RGBA").resize((320, 320)))]
                + c["views"], cols=4).save(os.path.join(a.out, "lookdev", f"{name}.jpg"), quality=85)
        if a.preview_dir and views is not None:
            verify_image(mesh, o, views, fby, T, agree, os.path.join(a.preview_dir, "build.jpg"),
                         os.path.join(a.out, "lookdev", f"{name}.jpg"))

    for o in objs:                           # template furniture: exact to the plan, coloured from the video
        m = templated.get(o["id"])
        if m is None:
            continue
        name = f"{o['id']}_{o['label'].replace(' ', '_')}"
        items.append((name, m, o["label"]))
        b = m.bounds
        objs_out.append({"id": o["id"], "label": o["label"], "node": name, "method": "template from the plan, video colours",
                         "static": o["label"] not in TP.TABLE,
                         "center": np.round(b.mean(0), 3).tolist(), "size": np.round(b[1] - b[0], 3).tolist(),
                         "yaw": round(float(o["yaw"]), 4), "bottom": round(float(b[0][1]), 3),
                         "footprint": np.round([[b[0][0], b[0][2]], [b[1][0], b[0][2]], [b[1][0], b[1][2]],
                                                [b[0][0], b[1][2]]], 3).tolist(),
                         "faces": int(len(m.faces)), "support": o.get("support"), "agreement": None, "verified": True})

    from shapely.geometry import Polygon as _Poly
    items, objs_out = tidy_overlaps(items, objs_out, _Poly(room["floor_polygon"]).buffer(0))
    report = [r for r in report if r["node"] in {o["node"] for o in objs_out}]
    for o in rugs:
        if not os.path.exists(os.path.join(a.out, "clean", f"{o['id']}.png")):
            continue
        m = PL.rug_mesh(o, Image.open(os.path.join(a.out, "clean", f"{o['id']}.png")))
        name = f"{o['id']}_rug"
        items.append((name, m, "rug"))
        b = m.bounds
        objs_out.append({"id": o["id"], "label": "rug", "node": name, "method": "flat textured", "static": True,
                         "center": np.round(b.mean(0), 3).tolist(), "size": np.round(b[1] - b[0], 3).tolist(),
                         "yaw": round(float(o["yaw"]), 4), "bottom": 0.0, "footprint": [], "faces": int(len(m.faces)),
                         "support": "floor", "agreement": None, "verified": True})

    # 4. room
    step += 1
    cols = room_colours(frames, T, room)
    room_items, lights = room_v2(room, cols, tex_path if os.path.exists(tex_path) else None)
    for i, (kind, mem) in enumerate(runs):   # fitted kitchen runs: one built-in piece each
        try:
            from shapely.geometry import Polygon as _Poly
            m, P = run_mesh(kind, mem, a.understand, room_c=np.array(_Poly(room["floor_polygon"]).centroid.coords[0]))
        except Exception as e:  # noqa: BLE001
            print(f"  (run {i}: not built — {str(e)[:100]})", flush=True)
            continue
        name = f"run{i}_{kind}_units"
        items.append((name, m, "cabinet"))
        b = m.bounds
        objs_out.append({"id": f"run{i}", "label": "counter" if kind == "base" else "cabinet", "node": name,
                         "method": "fitted run from the plan, video colours", "static": True,
                         "members": [o["id"] for o in mem],
                         "center": np.round(b.mean(0), 3).tolist(), "size": np.round(b[1] - b[0], 3).tolist(),
                         "yaw": 0.0, "bottom": round(float(b[0][1]), 3),
                         "footprint": np.round(np.array(P.exterior.coords)[:-1], 3).tolist() if kind == "base" else [],
                         "faces": int(len(m.faces)), "support": "floor" if kind == "base" else "wall",
                         "agreement": None, "verified": True})

    for o in direct:                         # pictures (panels) and round decor (lathes), straight from the video
        cam = None
        fr = fby.get(o["best_views"][0]["frame"])
        if fr is not None:
            cam = G.apply(T, fr["c2w"][None, :3, 3])[0, [0, 2]]
        try:
            m = panel_mesh(o, a.understand, cam) if o["label"] in PANEL else lathe_mesh(o, a.understand)
        except Exception as e:  # noqa: BLE001
            print(f"  ({o['id']} {o['label']}: not built from the video — {str(e)[:100]})", flush=True)
            m = None
        if m is None:
            continue
        name = f"{o['id']}_{o['label'].replace(' ', '_')}"
        items.append((name, m, o["label"]))
        b = m.bounds
        fp = [] if o["label"] in PANEL else [[b[0][0], b[0][2]], [b[1][0], b[0][2]], [b[1][0], b[1][2]], [b[0][0], b[1][2]]]
        objs_out.append({"id": o["id"], "label": o["label"], "node": name,
                         "method": "panel from the video" if o["label"] in PANEL else "turned from the video silhouette",
                         "static": o["label"] in PANEL or bool(o.get("static")),
                         "center": np.round(b.mean(0), 3).tolist(), "size": np.round(b[1] - b[0], 3).tolist(),
                         "yaw": round(float(o["yaw"]), 4), "bottom": round(float(b[0][1]), 3),
                         "footprint": np.round(fp, 3).tolist() if fp else [], "faces": int(len(m.faces)),
                         "support": o.get("support"), "agreement": None, "verified": True})

    for o in fixtures:                       # ceiling light strips: real emissive fixtures, and real light sources
        L = float(np.clip(o["size"][0], 0.6, 3.0))
        m = trimesh.creation.box(extents=[L, 0.04, 0.06])
        m.apply_transform(trimesh.transformations.rotation_matrix(-o["yaw"], [0, 1, 0]))
        y = min(room["ceiling_height"] - 0.03, o["center"][1]) if room.get("ceiling") else o["center"][1]
        m.apply_translation([o["center"][0], y, o["center"][2]])
        room_items.append((f"{o['id']}_light", PL.with_material(m, PL.pbr([1, 1, 1], 0.4, 0.0, emissive=[1.0, 0.97, 0.9])), "light"))
        lights.append({"type": "strip", "position": [round(o["center"][0], 3), round(y - 0.03, 3), round(o["center"][2], 3)],
                       "length": round(L, 3), "yaw": round(float(o["yaw"]), 4), "color": "#fff4e6", "intensity": 1.0})
    log_step(step, n_steps, f"room: {room['floor_area']} m² seen floor, {len(room['walls'])} observed walls"
             f"{', ceiling' if room.get('ceiling') else ', open top'}")

    n_settled = settle(items, objs_out)
    if n_settled:
        print(f"[build] {n_settled} objects that hung in the air set down on what is built under them", flush=True)
    scene = trimesh.Scene()
    for n, m, k in room_items + items:
        scene.add_geometry(m, node_name=n, geom_name=n)
    scene.export(os.path.join(a.out, "scene.glb"))
    step += 1
    poly = np.array(room["floor_polygon"])
    nav, walk, lo = B.nav_grid(poly, [o for o in objs_out if len(o["footprint"]) >= 3])
    spawn, yaw0 = B.spawn_point(walk, lo, nav["cellSize"])
    top = hero_render(scene, poly)
    Image.fromarray(top[..., :3]).save(os.path.join(a.out, "floorplan.png"))
    if a.preview_dir:
        Image.fromarray(top[..., :3]).save(os.path.join(a.preview_dir, "scene.jpg"), quality=88)
    json.dump(nav, open(os.path.join(a.out, "nav.json"), "w"))
    pois = B.place_list(objs_out)
    json.dump(pois, open(os.path.join(a.out, "pois.json"), "w"), indent=1)
    verified = [r for r in report if r["verified"]]
    manifest = {"name": a.name, "units": "metres", "mesh": "scene.glb", "nav": "nav.json", "pois": "pois.json",
                "eyeHeight": 1.6, "spawn": {"position": [spawn[0], 1.6, spawn[1]], "yaw": yaw0},
                "bounds": {"min": [float(poly[:, 0].min()), 0.0, float(poly[:, 1].min())],
                           "max": [float(poly[:, 0].max()), float(room["ceiling_height"]), float(poly[:, 1].max())]},
                "room": room, "assets": objs_out, "capturePath": [], "materials": "pbr", "lights": lights,
                "left_out": left_out,
                "verification": {"objects": len(report), "verified": len(verified),
                                 "mean_agreement": round(float(np.mean([r["agreement"] for r in report if r["agreement"] is not None])), 3)
                                 if any(r["agreement"] is not None for r in report) else None,
                                 "unverified": [r["node"] for r in report if not r["verified"]],
                                 "rejected": rejected},
                "pipeline": {"kind": "compositional", "style": "planned", "seconds": round(time.time() - t0)}}
    json.dump(manifest, open(os.path.join(a.out, "scene.json"), "w"), indent=1)
    log_step(step, n_steps, "scene written")
    print(f"[build] {len(objs_out)} objects ({len(verified)}/{len(report)} verified against the video, mean agreement "
          f"{manifest['verification']['mean_agreement']}) in {time.time() - t0:.0f}s -> "
          f"{os.path.getsize(os.path.join(a.out, 'scene.glb')) / 1e6:.1f} MB", flush=True)
    retry = [r["id"] for r in rejected if r.get("reused")]
    if retry:
        # never lose an object to a bad borrow: build again at once; every other asset is cached, and these are
        # now on the no-reuse list, so they get their own generated shape
        print(f"[build] borrowed shapes rejected for {', '.join(retry)}: generating their own and building again",
              flush=True)
        os.execv(sys.executable, [sys.executable] + sys.argv)


if __name__ == "__main__":
    main()
