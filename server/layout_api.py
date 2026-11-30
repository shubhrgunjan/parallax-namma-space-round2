"""
layout_api.py — server-side helpers for editing the plan (scene_graph.json) of a space.

  * upgrade()      older (v1) plans become version 2 (walls from the floor outline) so they can be edited and rebuilt
  * background()   a top-down photo of the scan (coloured metric points, highest surface below 2 m per 2 cm cell):
                   the reference the layout editor draws on
  * cameras()      the walkthrough path in plan coordinates
  * check_image()  a proposed object box drawn into the video frames that show it — "does this match the video?"
"""

import io
import json
import os

import numpy as np
from PIL import Image, ImageDraw


def load_dataset(processed):
    meta = json.load(open(os.path.join(processed, "transforms.json")))
    frames = []
    for fr in sorted(meta["frames"], key=lambda f: f["file_path"]):
        c2w = np.array(fr["transform_matrix"], np.float64)
        c2w[:3, 1:3] *= -1                                   # OpenGL -> OpenCV
        g = lambda k: fr.get(k, meta.get(k))                 # noqa: E731
        K = np.array([[g("fl_x"), 0, g("cx")], [0, g("fl_y"), g("cy")], [0, 0, 1]], np.float64)
        frames.append({"name": os.path.basename(fr["file_path"]), "path": os.path.join(processed, fr["file_path"]),
                       "K": K, "c2w": c2w})
    return meta, frames


def apply(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


def upgrade(graph):
    """v1 -> v2 in place: walls from the floor outline edges, defaults the editor and builder rely on."""
    room = graph.setdefault("room", {})
    if "walls" not in room:
        poly = room.get("floor_polygon") or []
        h = room.get("ceiling_height", 2.6)
        room["walls"] = [{"a": list(poly[i]), "b": list(poly[(i + 1) % len(poly)]), "height": h}
                         for i in range(len(poly))] if len(poly) >= 3 else []
        room.setdefault("ceiling", True)
    for o in graph.get("objects", []):
        o.setdefault("support", "floor")
        o.setdefault("best_views", [])
        o.setdefault("views", len(o.get("frames", [])))
        o.setdefault("score", 0.5)
    graph.setdefault("architecture", [])
    graph["version"] = 2
    return graph


def cameras(processed, T, every=2):
    try:
        _, frames = load_dataset(processed)
    except (OSError, KeyError, ValueError):
        return []
    c = apply(T, np.array([f["c2w"][:3, 3] for f in frames[::every]]))
    return np.round(c[:, [0, 2]], 3).tolist()


def background(processed, T, out_png, out_json, cell=0.02, max_h=2.0):
    """Top-down colour image of the scan in plan coordinates (x right, z down)."""
    meta, frames = load_dataset(processed)
    z = np.load(os.path.join(processed, "depth_prior.npz"))
    names = z["names"].tolist()
    idx = {n: i for i, n in enumerate(names)}
    W0, H0 = int(meta.get("w", 1600)), int(meta.get("h", 900))
    P, C = [], []
    rng = np.random.default_rng(0)
    for fr in frames:
        i = idx.get(fr["name"])
        if i is None:
            continue
        d = z["depth"][i].astype(np.float32)
        c = z["conf"][i].astype(np.float32)
        h, w = d.shape
        im = np.asarray(Image.open(fr["path"]).convert("RGB").resize((w, h), Image.BILINEAR))
        keep = (c >= np.quantile(c, 0.3)) & (d > 0)
        ys, xs = np.nonzero(keep)
        if len(ys) > 40000:
            s = rng.choice(len(ys), 40000, replace=False)
            ys, xs = ys[s], xs[s]
        K = fr["K"]
        u, v = (xs + 0.5) * W0 / w, (ys + 0.5) * H0 / h
        zz = d[ys, xs]
        cam = np.stack([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz], 1)
        P.append(apply(T, cam @ fr["c2w"][:3, :3].T + fr["c2w"][:3, 3]))
        C.append(im[ys, xs])
    P, C = np.concatenate(P), np.concatenate(C)
    ok = (P[:, 1] < max_h) & (P[:, 1] > -0.1)
    P, C = P[ok], C[ok]
    lo = np.percentile(P[:, [0, 2]], 0.5, 0) - 0.3
    hi = np.percentile(P[:, [0, 2]], 99.5, 0) + 0.3
    Wd, Hd = [int(np.ceil(x)) for x in (hi - lo) / cell]
    Wd, Hd = min(Wd, 6000), min(Hd, 6000)
    ix = np.clip(((P[:, 0] - lo[0]) / cell).astype(int), 0, Wd - 1)
    iz = np.clip(((P[:, 2] - lo[1]) / cell).astype(int), 0, Hd - 1)
    order = np.argsort(P[:, 1])                                # higher surfaces drawn last (what you see from above)
    img = np.full((Hd, Wd, 3), 18, np.uint8)
    img[iz[order], ix[order]] = C[order]
    # fill pinholes: a 3x3 max of the coverage mask, colours from neighbours
    filled = np.zeros((Hd, Wd), bool)
    filled[iz, ix] = True
    from PIL import ImageFilter
    pil = Image.fromarray(img)
    grown = pil.filter(ImageFilter.MaxFilter(3))
    m = Image.fromarray((~filled * 255).astype(np.uint8))
    pil.paste(grown, (0, 0), m)
    pil.save(out_png, optimize=True)
    json.dump({"bounds": [float(lo[0]), float(lo[1]), float(lo[0] + Wd * cell), float(lo[1] + Hd * cell)], "cell": cell},
              open(out_json, "w"))


def box_corners(c, size, yaw):
    cx, cy, cz = c
    w, h, d = size
    ux = np.array([np.cos(yaw), np.sin(yaw)])
    uz = np.array([-np.sin(yaw), np.cos(yaw)])
    out = []
    for y in (cy - h / 2, cy + h / 2):
        for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = np.array([cx, cz]) + ux * sx * w / 2 + uz * sz * d / 2
            out.append([p[0], y, p[1]])
    return np.array(out)


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def check_image(processed, graph, obj, box, n=2, width=640):
    """The box (centre, size, yaw) drawn into the n frames that show the object best (its own best views, else the
    frames looking most directly at the box)."""
    _, frames = load_dataset(processed)
    fby = {f["name"]: f for f in frames}
    T = np.array(graph["world_from_vggt"])
    Tinv = np.linalg.inv(T)
    C = apply(Tinv, box_corners(box["center"], box["size"], box["yaw"]))
    centre = C.mean(0)
    names = [v["frame"] for v in (obj or {}).get("best_views", []) if v.get("frame") in fby][:n]
    if len(names) < n:
        scored = []
        for f in frames:
            w2c = np.linalg.inv(f["c2w"])
            pc = w2c[:3, :3] @ centre + w2c[:3, 3]
            if pc[2] <= 0.2:
                continue
            u, v = (f["K"] @ pc)[:2] / pc[2]
            W0, H0 = 2 * f["K"][0, 2], 2 * f["K"][1, 2]
            if 0.1 * W0 < u < 0.9 * W0 and 0.1 * H0 < v < 0.9 * H0:
                scored.append((abs(u / W0 - 0.5) + abs(v / H0 - 0.5) + 0.05 * pc[2], f["name"]))
        names += [nm for _, nm in sorted(scored) if nm not in names][:n - len(names)]
    tiles = []
    for nm in names:
        f = fby[nm]
        im = Image.open(f["path"]).convert("RGB")
        dr = ImageDraw.Draw(im)
        w2c = np.linalg.inv(f["c2w"])
        pc = C @ w2c[:3, :3].T + w2c[:3, 3]
        if (pc[:, 2] > 0.05).all():
            uv = (pc @ f["K"].T)[:, :2] / pc[:, 2:3]
            for i, j in EDGES:
                dr.line([tuple(uv[i]), tuple(uv[j])], fill=(123, 131, 255), width=max(3, im.width // 300))
            # the base outline stronger: where it touches its support
            for i, j in EDGES[:4]:
                dr.line([tuple(uv[i]), tuple(uv[j])], fill=(52, 199, 123), width=max(4, im.width // 220))
        im.thumbnail((width, width))
        tiles.append(im)
    if not tiles:
        tiles = [Image.new("RGB", (width, width * 9 // 16), (21, 23, 28))]
    H = max(t.height for t in tiles)
    S = Image.new("RGB", (sum(t.width for t in tiles) + 8 * (len(tiles) - 1), H), (13, 14, 17))
    x = 0
    for t in tiles:
        S.paste(t, (x, 0))
        x += t.width + 8
    buf = io.BytesIO()
    S.save(buf, "JPEG", quality=84)
    return buf.getvalue()
