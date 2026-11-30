#!/usr/bin/env python3
"""
plan_scene.py — the hybrid build: a complete, physics-ready space straight from the layout plan, with no object
generation. What you see is the photo splat (scripts/plan_splat.py, added at publish); this writes everything behind
it, in seconds:

    python gen/plan_scene.py --understand work/x/understand --out work/x/composed --name "My room" [--preview-dir d]

  * scene.json   objects as measured in the video (footprint, height, bottom), room, spawn, bounds; no mesh
  * physics.json one convex collider per object: its footprint extruded from its bottom to its top, mass from the
                 category density table (gen/physics.py) times that volume; the observed walls come from scene.json
  * nav.json, pois.json, floorplan.png: walkable grid, one place per object, the plan drawn over the scan

Generated meshes are optional and slow (about a minute per object on the Thor): "Rebuild from layout" asks for them
(scene_graph.json gets "meshes": true) and gen/build_v2.py builds them in the background of a usable space.
"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_scene as B  # noqa: E402  (nav_grid, spawn_point: numpy + cv2 only)
from physics import ANCHOR, DENSITY, SOFT, STATIC_LABELS  # noqa: E402

WALK_UNDER = {"light", "painting", "mirror", "ceiling fan", "rug"}


def polygon_area(fp):
    x, z = fp[:, 0], fp[:, 1]
    return float(abs(np.dot(x, np.roll(z, 1)) - np.dot(z, np.roll(x, 1))) / 2)


def asset(o):
    h = max(float(o["size"][1]), 0.02)
    bottom = float(o["center"][1]) - h / 2
    return {"id": o["id"], "node": o["id"], "label": o["label"], "method": "measured",
            "center": [round(float(v), 4) for v in o["center"]], "size": [round(float(v), 4) for v in o["size"]],
            "yaw": round(float(o.get("yaw", 0.0)), 5), "bottom": round(bottom, 4),
            "footprint": [[round(float(x), 4), round(float(z), 4)] for x, z in (o.get("footprint") or [])],
            "support": o.get("support"), "static": bool(o.get("static")), "views": o.get("views"),
            "locked": bool(o.get("locked")), "verified": None}


def body(a):
    """One convex hull: the footprint prism. Footprints are already convex (the layout stores hulls)."""
    fp = np.asarray(a["footprint"], np.float64)
    if len(fp) < 3:
        return None
    y0, y1 = a["bottom"], a["bottom"] + a["size"][1]
    hull = [[float(x), y, float(z)] for y in (y0, y1) for x, z in fp]
    vol = polygon_area(fp) * a["size"][1]
    lab = a["label"]
    movable = not (lab in STATIC_LABELS or a["static"] or lab in ANCHOR or a["bottom"] > 1.6)
    mass = float(np.clip(DENSITY.get(lab, 150) * vol, 0.05, 60))
    return {"node": a["node"], "label": lab, "dynamic": movable, "friction": 0.9 if lab in SOFT else 0.6,
            "restitution": 0.05, "mass": round(mass, 3) if movable else 0.0, "settle": "measured in place",
            "hulls": [[[round(v, 4) for v in p] for p in hull]]}


# furniture you sit on, put things on or bump into: worth a generated mesh when the video didn't see enough of it
REQUIRED = {"sofa", "armchair", "chair", "bean bag", "stool", "bench", "table", "coffee table", "desk", "bed", "cabinet",
            "wardrobe", "shelf", "bookshelf", "refrigerator", "counter", "television", "washing machine"}
FACES = {"sofa": 12000, "bed": 12000, "armchair": 8000, "chair": 6000, "table": 6000, "coffee table": 5000,
         "cabinet": 4000, "counter": 6000, "refrigerator": 4000}


def load_masks(understand, oid):
    """The object's SAM 3 masks per frame (half processed resolution), as gen/layout.py saved them."""
    path = os.path.join(understand, "views", f"{oid}_masks.npz")
    if not os.path.exists(path):
        return {}
    z = np.load(path)
    sh = tuple(z["shape"])
    return {f: np.unpackbits(z[f"m{i}"])[:np.prod(sh)].reshape(sh).astype(bool) for i, f in enumerate(z["frames"].tolist())}


def prism(fp, bottom, height):
    """The footprint extruded from bottom to bottom + height (plan frame, Y up), fine enough to carry a photo texture."""
    import trimesh
    from shapely.geometry import Polygon
    m = trimesh.creation.extrude_polygon(Polygon(fp).buffer(0), max(height, 0.02))
    m.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]]))   # extrusion -> +Y
    m.apply_translation([0, bottom, 0])
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=max(0.04, height / 4), max_iter=8)
    return trimesh.Trimesh(v, f, process=True)


def room_outline(graph, assets, processed, walk_m=0.6):
    """The floor the space really has: the layout's seen floor, plus everywhere the phone was carried (the person
    filming walked there, so it is floor) and under every floor-standing object, as one solid outline. On M7 the seen
    floor alone left 69 of 140 cameras outside the room: the kitchen and the corridor had no floor, walls or nav."""
    from shapely.geometry import LineString, MultiPoint, Polygon
    from shapely.ops import unary_union
    parts = [Polygon(graph["room"]["floor_polygon"]).buffer(0)]
    if processed:
        T = np.array(graph["world_from_vggt"])
        _, frames = B.G.load_dataset(processed)
        C = B.G.apply(T, np.array([f["c2w"][:3, 3] for f in frames]))[:, [0, 2]]
        parts.append(LineString(C).buffer(walk_m) if len(C) > 1 else MultiPoint(C).buffer(walk_m))
    for x in assets:
        if len(x["footprint"]) >= 3 and x["bottom"] < 0.3:
            parts.append(Polygon(x["footprint"]).buffer(0.05))
    u = unary_union(parts).buffer(0.25).buffer(-0.25)            # close the seams between the pieces
    if u.geom_type != "Polygon":
        u = max(u.geoms, key=lambda g_: g_.area)
    u = Polygon(u.exterior).simplify(0.05)                        # no holes: a hole in a floor is a missed patch
    return np.asarray(u.exterior.coords[:-1], np.float64), float(u.area)


def in_ring(xz, ring):
    """Points inside a polygon ring (ray casting, vectorised over points)."""
    x, z = xz[:, 0], xz[:, 1]
    out = np.zeros(len(xz), bool)
    for i in range(len(ring)):
        x0, z0 = ring[i - 1]
        x1, z1 = ring[i]
        out ^= ((z0 > z) != (z1 > z)) & (x < x0 + (z - z0) * (x1 - x0) / ((z1 - z0) if z1 != z0 else 1e-12))
    return out


def depth_walls(pts, assets, top, cell=0.05, min_len=0.4):
    """Walls straight from the depth: points on vertical surfaces between knee and head height that are not inside
    any object's footprint, rasterised on a grid, straight runs found by a line detector. They stand wherever the
    video saw them: inside the walked outline (a kitchen backsplash behind a counter), on it, or beyond it (a
    corridor wall nobody walked up to). Returns [(a, b)] segments in plan x, z."""
    import cv2
    from shapely.geometry import Polygon
    B3 = pts[(pts[:, 1] > 0.4) & (pts[:, 1] < min(2.0, top - 0.2))]
    if len(B3) < 200:
        return []
    band, y = B3[:, [0, 2]], B3[:, 1]
    inside = np.zeros(len(band), bool)          # an object's own front is not a wall (cabinets, fridge, sofa back)...
    for x in assets:
        if len(x["footprint"]) >= 3:
            fp = Polygon(x["footprint"]).buffer(0.06)
            ring = np.asarray(fp.exterior.coords[:-1]) if fp.geom_type == "Polygon" else np.zeros((0, 2))
            if len(ring) >= 3:            # ...but above it may be: a backsplash over a counter that runs to the wall
                inside |= in_ring(band, ring) & (y <= x["bottom"] + x["size"][1] + 0.05)
    band = band[~inside]
    lo = band.min(0) - 0.5
    ij = np.floor((band - lo) / cell).astype(int)
    H, W = ij[:, 1].max() + 2, ij[:, 0].max() + 2
    cnt = np.zeros((H, W), np.int32)
    np.add.at(cnt, (ij[:, 1], ij[:, 0]), 1)
    img = (cnt >= max(3, int(np.percentile(cnt[cnt > 0], 60)))).astype(np.uint8) * 255
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    lines = cv2.HoughLinesP(img, 1, np.pi / 180, threshold=int(0.3 / cell), minLineLength=int(min_len / cell),
                            maxLineGap=int(0.25 / cell))
    segs = []
    for x0, y0, x1, y1 in (lines[:, 0] if lines is not None else []):
        A = lo + (np.array([x0, y0]) + 0.5) * cell
        Bp = lo + (np.array([x1, y1]) + 0.5) * cell
        segs.append((A, Bp))
    segs.sort(key=lambda sg: -np.linalg.norm(sg[1] - sg[0]))
    out = []
    for A, Bp in segs:                       # drop runs that repeat a longer one already kept

        def near_kept(P):
            for a2, b2 in out:
                ab = b2 - a2
                t = np.clip(np.dot(P - a2, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
                if np.linalg.norm(a2 + t * ab - P) < 0.12:
                    return True
            return False
        if near_kept(A) and near_kept(Bp):
            continue
        out.append((A, Bp))
    return out


def seen_through(A, Bp, frames, depth, T, hw, heights=(0.6, 1.2, 1.7)):
    """Did the cameras see past this candidate wall? Points on it are projected into every 3rd frame; where the
    measured depth there is clearly farther than the point, the view went through it, so nothing stands there (a
    curtain edge, a tall object's top, clutter). Free-space carving, the same evidence gen/layout.py trims walls with."""
    Tinv = np.linalg.inv(T)
    S = np.array([[A[0] + (Bp[0] - A[0]) * f, h, A[1] + (Bp[1] - A[1]) * f] for f in (0.15, 0.5, 0.85) for h in heights])
    raw = S @ Tinv[:3, :3].T + Tinv[:3, 3]
    H, W = hw
    seen = through = 0
    for fr in frames[::3]:
        if fr["name"] not in depth:
            continue
        w2c = np.linalg.inv(fr["c2w"])
        pc = raw @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        ok = z > 0.05
        u = fr["K"][0, 0] * pc[:, 0] / np.maximum(z, 1e-6) + fr["K"][0, 2]
        v = fr["K"][1, 1] * pc[:, 1] / np.maximum(z, 1e-6) + fr["K"][1, 2]
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not ok.any():
            continue
        d = depth[fr["name"]][0]
        dz = d[(v[ok] / H * d.shape[0]).astype(int), (u[ok] / W * d.shape[1]).astype(int)]
        seen += int(ok.sum())
        through += int((dz > z[ok] * 1.08 + 0.1 * np.median(z[ok])).sum())
    return seen >= 6 and through > 0.5 * seen


def reach_walls(poly, segs, max_gap=1.5):
    """The floor outline extended out to walls the depth saw just beyond it (a corridor nobody walked to the end of)."""
    from shapely.geometry import LineString, MultiPoint, Polygon
    from shapely.ops import unary_union
    P = Polygon(poly).buffer(0)
    reach = []
    for A, Bp in segs:
        seg = LineString([A, Bp])
        if 0.02 < seg.distance(P) < max_gap:
            near_pts = [P.exterior.interpolate(P.exterior.project(seg.interpolate(f, normalized=True))) for f in (0, 0.5, 1)]
            reach.append(MultiPoint([*seg.coords, *[q.coords[0] for q in near_pts]]).convex_hull)
    if not reach:
        return poly
    U = unary_union([P, *reach]).buffer(0.02).buffer(-0.02)
    if U.geom_type != "Polygon":
        U = max(U.geoms, key=lambda g_: g_.area)
    # simplified like room_outline: the hull unions leave hundreds of tiny edges, and the shell's face count (and its
    # texture bake: 11 s -> 291 s on M7) grows with every one of them
    return np.asarray(Polygon(U.exterior).simplify(0.08).exterior.coords[:-1], np.float64)


def shell(room, poly, pts=None, cams=None, near=0.35, piece=0.5, extra=()):
    """Floor and ceiling over the whole outline; a wall on each short piece of the outline only where the video shows
    one: a wall the layout listed, or enough depth points on a vertical surface there (pts: plan-frame points from the
    depth maps). A piece the phone was carried through (cams: plan-frame camera path) is an opening. A full extrusion
    puts slabs across doorways (grey panels mid-room on M7); listed walls alone miss real ones (the kitchen backsplash,
    the corridor). One mesh with separate floor / wall / ceiling pieces, named room_shell for physics."""
    import trimesh
    from shapely.geometry import Polygon
    top = float(room.get("ceiling_height") or 2.6)
    P = Polygon(poly).buffer(0)
    v2, f2 = trimesh.creation.triangulate_polygon(P)
    floor = trimesh.Trimesh(np.c_[v2[:, 0], np.zeros(len(v2)), v2[:, 1]], f2, process=True)
    if floor.face_normals[:, 1].mean() < 0:
        floor.invert()
    ceil = trimesh.Trimesh(np.c_[v2[:, 0], np.full(len(v2), top), v2[:, 1]], f2, process=True)
    if ceil.face_normals[:, 1].mean() > 0:
        ceil.invert()
    walls = [(np.array(w["a"], float), np.array(w["b"], float)) for w in room.get("walls", [])]
    band = pts[(pts[:, 1] > 0.4) & (pts[:, 1] < min(2.0, top - 0.2))][:, [0, 2]] if pts is not None and len(pts) else None

    def seg_dist(P, a, b):
        ab = b - a
        t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)

    ring = np.asarray(poly, float)
    ccw = 0.5 * np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]) > 0

    def wall_offset(p0, p1):
        """How far outside this piece of the outline the wall stands (metres), or None for an opening."""
        e = p1 - p0
        L = float(np.linalg.norm(e))
        if L < 1e-6:
            return None
        u = e / L
        n = np.array([u[1], -u[0]]) if ccw else np.array([-u[1], u[0]])   # outward
        if cams is not None and len(cams):
            t = (cams - p0) @ u
            d = (cams - p0) @ n
            if np.any((t > -0.1) & (t < L + 0.1) & (d > -0.3) & (d < 0.9)):
                return None                                # the phone was carried through here: an opening
        m = (p0 + p1) / 2
        if any(seg_dist(m[None], a, b)[0] < near for a, b in walls):
            return 0.0                                     # a wall the layout listed
        if band is None:
            return None
        t = (band - p0) @ u
        d = (band - p0) @ n
        sel = (t > 0) & (t < L) & (d > -0.15) & (d < 0.8)  # a vertical surface on or just outside this piece
        if sel.sum() < 25 * max(L / piece, 0.2):
            return None
        return float(max(0.0, np.median(d[sel])))

    parts, placed = [floor, ceil], []
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        k_n = max(1, int(np.ceil(np.linalg.norm(b - a) / piece)))
        for k in range(k_n):                     # short pieces: an edge can be part wall, part opening
            p0, p1 = a + (b - a) * k / k_n, a + (b - a) * (k + 1) / k_n
            off = wall_offset(p0, p1)
            if off is None:
                continue
            u = (p1 - p0) / np.linalg.norm(p1 - p0)
            n = np.array([u[1], -u[0]]) if ccw else np.array([-u[1], u[0]])
            q0, q1 = p0 + n * off, p1 + n * off
            placed.append((q0, q1))
            V = np.array([[q0[0], 0, q0[1]], [q1[0], 0, q1[1]], [q1[0], top, q1[1]], [q0[0], top, q0[1]]])
            q = trimesh.Trimesh(V, [[0, 1, 2], [0, 2, 3]], process=False)
            if np.dot(q.face_normals[0][[0, 2]], n) > 0:                  # face into the room
                q.invert()
            parts.append(q)
            if off > 0.02:                       # floor and ceiling strips out to where the wall really stands
                for y, up in ((0.0, True), (top, False)):
                    S = np.array([[p0[0], y, p0[1]], [p1[0], y, p1[1]], [q1[0], y, q1[1]], [q0[0], y, q0[1]]])
                    st = trimesh.Trimesh(S, [[0, 1, 2], [0, 2, 3]], process=False)
                    if (st.face_normals[0][1] > 0) != up:
                        st.invert()
                    parts.append(st)
    # walls the outline cannot reach (a backsplash inside the walked outline, a corridor wall beyond it): the depth
    # walls that no outline wall already covers, one-sided toward the cameras (a coincident back face would make the
    # texture baker flicker between the two)
    def covered(A, Bp):
        def near_placed(P):
            for a_, b_ in placed:
                ab = b_ - a_
                t = np.clip(np.dot(P - a_, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
                if np.linalg.norm(a_ + t * ab - P) < 0.3:
                    return True
            return False
        return sum(near_placed(A + (Bp - A) * f) for f in (0.1, 0.5, 0.9)) >= 2
    added = []
    for A, Bp in extra:
        if covered(A, Bp):
            continue
        mid = (A + Bp) / 2
        u = (Bp - A) / max(np.linalg.norm(Bp - A), 1e-9)
        n = np.array([-u[1], u[0]])
        if cams is not None and len(cams):
            c = cams[np.argmin(np.linalg.norm(cams - mid, axis=1))]
            n = n if np.dot(c - mid, n) > 0 else -n                    # face the side the camera saw it from
        V = np.array([[A[0], 0, A[1]], [Bp[0], 0, Bp[1]], [Bp[0], top, Bp[1]], [A[0], top, A[1]]])
        q = trimesh.Trimesh(V, [[0, 1, 2], [0, 2, 3]], process=False)
        if np.dot(q.face_normals[0][[0, 2]], n) < 0:
            q.invert()
        parts.append(q)
        added.append((A, Bp))
    m = trimesh.util.concatenate(parts)
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=0.12, max_iter=12)
    return trimesh.Trimesh(v, f, process=False), placed, added


def merge_walls(segs, angle_deg=6.0, gap=0.08):
    """Join wall pieces that continue each other (shared end, same direction) into long straight walls: clean wall
    boxes without seams every half metre."""
    segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b in segs]
    out = []
    for a, b in segs:
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        if out:
            pa, pb = out[-1]
            pd = (pb - pa) / max(np.linalg.norm(pb - pa), 1e-9)
            if np.linalg.norm(pb - a) < gap and abs(float(np.dot(d, pd))) > np.cos(np.radians(angle_deg)):
                out[-1] = (pa, b)
                continue
        out.append((a, b))
    return out


def room_for_build(graph, assets, processed):
    """The room gen/build_v2.py builds (clean wall boxes, painted, a floor material, a ceiling): the full outline
    (seen floor + walked path + furniture, run out to walls just beyond it) and the walls the video shows (along the
    outline, plus depth walls the cameras did not see through), merged into straight runs; ceiling always on."""
    from PIL import Image as _I
    room = dict(graph["room"])
    poly, area = room_outline(graph, assets, processed)
    T = np.array(graph["world_from_vggt"])
    _, frames = B.G.load_dataset(processed)
    depth = B.G.load_depth(processed)
    W0, H0 = _I.open(frames[0]["path"]).size
    rng = np.random.default_rng(0)
    pts = B.G.apply(T, np.concatenate([B.G.unproject(*depth[f["name"]], f["K"], f["c2w"], (H0, W0), max_pts=2000, rng=rng)
                                       for f in frames[::2] if f["name"] in depth]))
    cams = B.G.apply(T, np.array([f["c2w"][:3, 3] for f in frames]))[:, [0, 2]]
    top = float(room.get("ceiling_height") or 2.6)
    cand = depth_walls(pts, assets, top)
    segs = [sg for sg in cand if not seen_through(sg[0], sg[1], frames, depth, T, (H0, W0))]
    poly = reach_walls(poly, segs)
    _, placed, added = shell(dict(room, floor_polygon=poly.tolist()), poly, pts, cams, extra=segs)
    walls = merge_walls(placed) + [(a_, b_) for a_, b_ in added]
    # a short piece touching no other wall is a lone slab standing in the room (a pillar edge, a door leaf): drop it
    ends = [np.asarray(p) for w in walls for p in w]
    def touches(w):        # its own two ends always match; a third is another wall meeting it
        return sum(min(np.linalg.norm(np.asarray(p) - e) for p in w) < 0.12 for e in ends) > 2
    walls = [w for w in walls if np.linalg.norm(np.asarray(w[1]) - np.asarray(w[0])) >= 0.6 or touches(w)]
    from shapely.geometry import Polygon
    room.update(floor_polygon=np.round(poly, 3).tolist(), floor_area=round(float(Polygon(poly).area), 2),
                seen_floor_area=graph["room"].get("floor_area"), ceiling=True,
                walls=[{"a": np.round(a_, 3).tolist(), "b": np.round(b_, 3).tolist(), "height": top} for a_, b_ in walls
                       if np.linalg.norm(b_ - a_) > 0.15])
    print(f"[plan] room for the build: {room['floor_area']} m² floor ({graph['room'].get('floor_area')} seen), "
          f"{len(room['walls'])} walls ({len(graph['room'].get('walls', []))} listed by the layout), ceiling on", flush=True)
    return room


def generated_meshes(folder):
    """{node: mesh in the plan frame} from a gen/build_v2.py --only build (generated + fitted to the video)."""
    import trimesh
    path = os.path.join(folder or "", "scene.glb")
    if not folder or not os.path.exists(path):
        return {}
    sc = trimesh.load(path, force="scene", process=False)
    out = {}
    for node in sc.graph.nodes_geometry:
        M, g = sc.graph[node]
        out[node] = sc.geometry[g].copy().apply_transform(M)
    return out


def world(graph, assets, understand, processed, out, generated=None):
    """Every object its own mesh, measured from the video where it was seen well (TSDF fusion of its masked depth,
    gen/fusion.py), its measured footprint prism otherwise; the room shell; all textured from the video frames
    (gen/texture.py). Objects that are furniture and were seen too little to fuse are flagged needs_mesh: the only
    ones "Rebuild from layout" generates. Returns (scene.glb path, needs_mesh ids, per-object method)."""
    import trimesh
    from fusion import fuse
    from texture import TextureBaker
    T = np.array(graph["world_from_vggt"])
    mpu = graph["frame"]["metresPerUnit"]
    _, frames = B.G.load_dataset(processed)
    depth = B.G.load_depth(processed)
    items, masks, needs, methods = [], {}, [], {}
    gen = generated_meshes(generated)
    t0 = time.time()
    for k, x in enumerate(assets):
        fp = np.asarray(x["footprint"], np.float64)
        base = prism(fp, x["bottom"], x["size"][1]) if len(fp) >= 3 else \
            B.box_mesh([max(v, 0.03) for v in x["size"]], x["yaw"], x["center"])
        mk = load_masks(understand, x["id"])
        mesh, method = base, "measured box"
        if x["node"] in gen:                  # asked for ("needs_mesh"): generated shape, fitted, video texture below
            mesh, method = B.simplify(gen[x["node"]], FACES.get(x["label"], 6000)), "generated shape, video texture"
        elif mk and max(x["size"]) > 0.12:
            fused, st = fuse(x, base, frames, depth, mk, T, mpu)
            if fused is not None and fused.volume > 0.25 * max(base.volume, 1e-6) and \
                    np.all(fused.extents < 1.5 * base.extents + 0.1):
                mesh = B.simplify(fused, FACES.get(x["label"], 3000))
                method = f"fused from the video ({st['frames']} views)"
        if method == "measured box" and x["label"] in REQUIRED and max(x["size"]) > 0.3:
            needs.append(x["id"])
        methods[x["id"]] = method
        items.append((x["node"], mesh, "object"))
        if mk:
            masks[x["node"]] = mk
        print(f"step {k + 1}/{len(assets) + 2} ({100 * (k + 1) / (len(assets) + 2):.1f}%) {x['node']}: {method}", flush=True)
    poly = np.asarray(graph["room"]["floor_polygon"], np.float64)
    from PIL import Image as _I
    W0, H0 = _I.open(frames[0]["path"]).size
    rng = np.random.default_rng(0)
    pts = B.G.apply(T, np.concatenate([B.G.unproject(*depth[f["name"]], f["K"], f["c2w"], (H0, W0), max_pts=2000, rng=rng)
                                       for f in frames[::2] if f["name"] in depth]))
    cams = B.G.apply(T, np.array([f["c2w"][:3, 3] for f in frames]))[:, [0, 2]]
    top = float(graph["room"].get("ceiling_height") or 2.6)
    cand = depth_walls(pts, assets, top)
    segs = [sg for sg in cand if not seen_through(sg[0], sg[1], frames, depth, T, (H0, W0))]
    print(f"[plan] depth walls: {len(cand)} found, {len(cand) - len(segs)} rejected (the cameras saw through them)", flush=True)
    poly = reach_walls(poly, segs)
    shell_mesh, placed, added = shell(graph["room"], poly, pts, cams, extra=segs)
    print(f"[plan] walls: {len(placed)} along the outline, {len(added)} more from the depth "
          f"({sum(np.linalg.norm(b_ - a_) for a_, b_ in added):.1f} m)", flush=True)
    items.append(("room_shell", shell_mesh, "shell"))
    print(f"[plan] meshes in {time.time() - t0:.0f}s; baking video textures", flush=True)
    t1 = time.time()
    baked = TextureBaker(frames, T, every=2).bake(
        items, masks, texel={"shell": 0.03, "object": 0.01, "panel": 0.015},
        max_size={"shell": 2048, "object": 1024, "panel": 1024}, gain="auto")
    scene = trimesh.Scene()
    for name, _, _ in items:
        scene.add_geometry(baked[name][0], node_name=name, geom_name=name)
    path = os.path.join(out, "scene.glb")
    scene.export(path)
    print(f"step {len(assets) + 2}/{len(assets) + 2} (100%) video textures baked in {time.time() - t1:.0f}s "
          f"-> {os.path.getsize(path) / 1e6:.1f} MB", flush=True)
    return path, needs, methods


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--understand", required=True, help="layout output (scene_graph.json)")
    ap.add_argument("--out", required=True, help="composed/ directory")
    ap.add_argument("--name", default="Space")
    ap.add_argument("--preview-dir", help="the job's preview/ (plan.jpg becomes floorplan.png)")
    ap.add_argument("--processed", help="processed/ (cameras, depth): with --world")
    ap.add_argument("--generated", help="a gen/build_v2.py --only build: its meshes replace those objects' boxes")
    ap.add_argument("--room-only", action="store_true",
                    help="write the full room (outline, walls, ceiling) into scene_graph.json for gen/build_v2.py, "
                         "keeping the layout's own room as room_seen; nothing else")
    ap.add_argument("--world", action="store_true",
                    help="every object its own mesh (fused from the video or its measured box) and the room, "
                         "textured from the video: scene.glb for gen/physics.py")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    graph = json.load(open(os.path.join(a.understand, "scene_graph.json")))
    if a.room_only:
        graph.setdefault("room_seen", graph["room"])            # the layout's own room, kept for re-runs
        graph["room"] = graph["room_seen"]
        assets0 = [asset(o) for o in graph["objects"]]
        graph["room"] = room_for_build(graph, assets0, a.processed)
        json.dump(graph, open(os.path.join(a.understand, "scene_graph.json"), "w"), indent=1)
        return
    room = graph["room"]
    assets = [asset(o) for o in graph["objects"]]
    for x in assets:                      # GLB node names: readable, and what physics.json and the viewer key on
        x["node"] = f"{x['id']}_{x['label'].replace(' ', '_')}"
    if a.world:                           # the real floor: seen floor + the walked path + under the furniture
        poly, area = room_outline(graph, assets, a.processed)
        print(f"[plan] floor outline {room.get('floor_area')} m² seen -> {area:.1f} m² with the walked path and "
              f"furniture", flush=True)
        room = dict(room, floor_polygon=np.round(poly, 3).tolist(), floor_area=round(area, 2), seen_floor_area=room.get("floor_area"))
        graph["room"] = room
    else:
        poly = np.asarray(room["floor_polygon"], np.float64)
    bodies = [b for b in (body(x) for x in assets) if b]
    nav, walk, lo = B.nav_grid(poly, [x for x in assets if len(x["footprint"]) >= 3 and x["label"] not in WALK_UNDER])
    spawn, yaw0 = B.spawn_point(walk, lo, nav["cellSize"])

    pois = B.place_list(assets, extra_tag="measured")

    manifest = {"name": a.name, "units": "metres", "nav": "nav.json", "pois": "pois.json", "physics": "physics.json",
                "eyeHeight": 1.6, "spawn": {"position": [spawn[0], 1.6, spawn[1]], "yaw": yaw0},
                "bounds": {"min": [float(poly[:, 0].min()), 0.0, float(poly[:, 1].min())],
                           "max": [float(poly[:, 0].max()), float(room["ceiling_height"]), float(poly[:, 1].max())]},
                "room": room, "assets": assets, "capturePath": [],
                "pipeline": {"kind": "plan", "style": "hybrid", "seconds": round(time.time() - t0, 1)}}
    guessed = os.path.exists(os.path.join(os.path.dirname(os.path.abspath(a.understand)), "processed", "SCALE_GUESSED"))
    manifest["scale_source"] = "assumed phone height (MapAnything failed)" if guessed else "MapAnything metric depth"
    if guessed:   # the viewer shows quality.warnings when the space opens: sizes must never be silently wrong
        manifest["quality"] = {"warnings": ["Sizes are estimated from an assumed phone height (metric scale failed). "
                                            "Rebuild once MapAnything works before trusting measurements."]}
    if a.world:
        glb, needs, methods = world(graph, assets, a.understand, a.processed, a.out, a.generated)
        for x in assets:
            x["method"] = methods[x["id"]]
        manifest["mesh"] = "scene.glb"
        manifest.pop("physics", None)                   # gen/physics.py writes it from the meshes next
        manifest["pipeline"].update(kind="world", style="measured")
        manifest["needs_mesh"] = needs
        for o in graph["objects"]:                      # what "Rebuild from layout" generates, and nothing else
            o["needs_mesh"] = o["id"] in needs
        json.dump(graph, open(os.path.join(a.understand, "scene_graph.json"), "w"), indent=1)
        print(f"[plan] world: {sum(m.startswith('fused') for m in methods.values())} fused from the video, "
              f"{len(needs)} need a generated mesh: {', '.join(needs) or 'none'}", flush=True)
    json.dump(nav, open(os.path.join(a.out, "nav.json"), "w"))
    json.dump(pois, open(os.path.join(a.out, "pois.json"), "w"), indent=1)
    if not a.world:
        json.dump({"gravity": [0, -9.81, 0], "bodies": bodies, "shell": {"walls": "scene.json room.walls"}},
                  open(os.path.join(a.out, "physics.json"), "w"))
    json.dump(manifest, open(os.path.join(a.out, "scene.json"), "w"), indent=1)
    plan = os.path.join(a.preview_dir or "", "plan.jpg")
    if a.preview_dir and os.path.exists(plan):
        from PIL import Image
        Image.open(plan).convert("RGB").save(os.path.join(a.out, "floorplan.png"))
        shutil.copy(plan, os.path.join(a.preview_dir, "scene.jpg"))
    print(f"[plan] {len(assets)} objects, {len(bodies)} colliders, {room.get('floor_area')} m² floor, "
          f"{len(room.get('walls', []))} observed walls · {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
