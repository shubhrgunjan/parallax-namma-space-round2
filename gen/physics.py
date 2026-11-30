#!/usr/bin/env python3
"""
physics.py — Stage C: make the composed scene physically consistent and simulation-ready.

    python gen/physics.py --scene work/x/composed

  * collision shapes: convex decomposition (V-HACD) for concave furniture (an L-sofa is not its convex hull),
    a single convex hull for compact things; the room shell is a static triangle mesh
  * mass from category density x volume, friction/restitution per material class
  * fixtures (cabinets, counters, fridge, lights, fans, wall items) are static; everything else is dynamic
  * settle: objects are dropped from just above their fitted pose and simulated under gravity, so they rest on
    the floor or on what supports them and stop interpenetrating. Anything that slides or tips far is put back
    at its fitted pose as static — the scene never ends up with things flying around
Rewrites scene.glb with the settled poses and writes physics.json (colliders + body parameters) for the viewer.
"""

import argparse
import json
import os
import tempfile
import time

import numpy as np
import trimesh

DENSITY = {"sofa": 60, "armchair": 70, "chair": 120, "ottoman": 90, "bed": 80, "table": 300, "coffee table": 250,
           "pillow": 30, "bag": 80, "backpack": 80, "suitcase": 120, "shoe": 250, "box": 150, "bucket": 150,
           "bottle": 400, "plant": 300, "lamp": 200, "basket": 100, "laptop": 600, "trash can": 120}
ANCHOR = {"sofa", "armchair", "bed", "table", "coffee table", "ottoman", "chair", "desk", "suitcase"}
UPRIGHT = {"shoe", "bottle", "bucket", "bag", "backpack", "box", "basket", "trash can", "bin", "plant", "lamp", "jar"}
SOFT = {"sofa", "ottoman", "pillow", "bag", "backpack", "shoe"}
STATIC_LABELS = {"refrigerator", "cabinet", "wardrobe", "counter", "stove", "sink", "washing machine", "light",
                 "ceiling fan", "painting", "mirror", "air conditioner", "shelf", "television"}
CONCAVE = {"sofa", "armchair", "chair", "bed", "table", "coffee table", "ottoman", "lamp", "plant"}


VHACD_RES = 200000


def convex_parts(mesh, concave):
    if not concave:
        return [mesh.convex_hull]
    import pybullet as p
    d = tempfile.mkdtemp()
    src, out = os.path.join(d, "in.obj"), os.path.join(d, "out.obj")
    mesh.export(src)
    p.vhacd(src, out, os.path.join(d, "log.txt"), resolution=VHACD_RES, maxNumVerticesPerCH=48, concavity=0.004)
    parts = trimesh.load(out, force="scene", process=False)
    geoms = list(parts.geometry.values()) if isinstance(parts, trimesh.Scene) else [parts]
    if len(geoms) == 1:  # V-HACD writes all hulls into one OBJ object: split them apart again
        geoms = geoms[0].split(only_watertight=False)
    geoms = [g.convex_hull for g in geoms if len(g.vertices) >= 4 and g.volume > 1e-7]
    return geoms or [mesh.convex_hull]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--vhacd-resolution", type=int, default=200000)
    ap.add_argument("--movable-furniture", action="store_true",
                    help="measured (world) builds: chairs, tables, sofas... are rigid bodies you can push, kept exactly "
                         "where they were measured and at rest until touched; built-in fixtures stay fixed")
    a = ap.parse_args()
    global VHACD_RES
    VHACD_RES = a.vhacd_resolution
    import pybullet as p

    t0 = time.time()
    man = json.load(open(os.path.join(a.scene, "scene.json")))
    if (man.get("pipeline") or {}).get("kind") == "world":
        a.movable_furniture = True            # measured in place: furniture is pushable, not pinned (world builds)
    sc = trimesh.load(os.path.join(a.scene, "scene.glb"), force="scene", process=False)
    meshes = {name: sc.geometry[g].copy().apply_transform(sc.graph.get(name)[0]) if name in sc.graph.nodes_geometry else None
              for name, g in ((n, sc.graph[n][1]) for n in sc.graph.nodes_geometry)}

    p.connect(p.DIRECT)
    p.setGravity(0, -9.81, 0)
    p.setPhysicsEngineParameter(numSolverIterations=60)
    slab = p.createCollisionShape(p.GEOM_BOX, halfExtents=[60, 0.5, 60])
    p.createMultiBody(0, slab, basePosition=[0, -0.5, 0])  # settling only needs the floor; walls matter for walking

    assets = sorted(man["assets"], key=lambda o: o["bottom"])
    phys, settled, pinned, snapped = [], 0, 0, 0

    def place(node, M):
        g = sc.graph[node][1]
        sc.geometry[g].apply_transform(sc.graph.get(node)[0])
        sc.geometry[g].apply_transform(M)
        sc.graph.update(node, matrix=np.eye(4))

    def body(parts, com, mass):
        shapes = [p.createCollisionShape(p.GEOM_MESH, vertices=(pt.vertices - com).tolist()) for pt in parts]
        if len(shapes) == 1:
            return p.createMultiBody(mass, shapes[0], basePosition=com.tolist())
        n = len(shapes)
        return p.createMultiBody(mass, -1, basePosition=com.tolist(), linkMasses=[mass / n] * n, linkCollisionShapeIndices=shapes,
                                 linkVisualShapeIndices=[-1] * n, linkPositions=[[0, 0, 0]] * n, linkOrientations=[[0, 0, 0, 1]] * n,
                                 linkInertialFramePositions=[[0, 0, 0]] * n, linkInertialFrameOrientations=[[0, 0, 0, 1]] * n,
                                 linkParentIndices=[0] * n, linkJointTypes=[p.JOINT_FIXED] * n, linkJointAxis=[[0, 0, 0]] * n)

    def overlapping(bid):
        p.performCollisionDetection()
        return any(c[8] < -0.004 for c in p.getContactPoints(bodyA=bid) if c[2] != bid)

    for o in assets:
        m = meshes.get(o["node"])
        if m is None:
            continue
        ext = m.extents
        # light or thin props (keyboards, phones, papers) jitter as dynamic bodies: they stay put unless pushed hard
        tiny = float(min(ext)) < 0.03 or float(DENSITY.get(o["label"], 150) * max(m.convex_hull.volume, 1e-6)) < 0.5
        movable = not (o["label"] in STATIC_LABELS or o.get("static") or o["label"] in ANCHOR or o["bottom"] > 1.6 or tiny)
        concave = o["label"] in CONCAVE
        rec = {"node": o["node"], "label": o["label"], "dynamic": movable, "friction": 0.9 if o["label"] in SOFT else 0.6,
               "restitution": 0.05}
        free_furniture = a.movable_furniture and o["label"] in ANCHOR and not o.get("static") and not tiny \
            and o["label"] not in STATIC_LABELS and o["bottom"] < 0.3
        if not movable:
            # anchors: keep the fitted pose, upright; floor-standing ones rest exactly on the floor
            M = np.eye(4)
            if o.get("support") == "floor" and 0 < o["bottom"] < 0.25:
                M[1, 3] = -o["bottom"]
                snapped += 1
            if M[1, 3]:
                place(o["node"], M)
                m = m.copy().apply_transform(M)
            parts = convex_parts(m, concave)
            com = m.bounds.mean(0)
            body(parts, com, 0.0)                 # a fixed support while the small things settle around it
            if free_furniture:                    # ...but in the world it is a body you can push: real mass, at rest
                vol = sum(pt.volume for pt in parts)
                rec.update(dynamic=True, mass=round(float(np.clip(DENSITY.get(o["label"], 150) * vol, 2.0, 120)), 3),
                           settle="measured in place, at rest until touched",
                           hulls=[np.round(pt.vertices, 4).tolist() for pt in parts])
                phys.append(rec)
                o["bottom"] = round(float(m.bounds[0][1]), 3)
                continue
            rec.update(mass=0.0, settle="anchored", hulls=[np.round(pt.vertices, 4).tolist() for pt in parts])
            phys.append(rec)
            o["bottom"] = round(float(m.bounds[0][1]), 3)
            continue
        parts = convex_parts(m, concave)
        com = m.centroid if m.is_volume else m.bounds.mean(0)
        vol = sum(pt.volume for pt in parts)
        mass = float(np.clip(DENSITY.get(o["label"], 150) * vol, 0.05, 60))
        bid = body(parts, com + [0, 0.01, 0], mass)
        p.changeDynamics(bid, -1, lateralFriction=rec["friction"], restitution=0.05, linearDamping=0.5, angularDamping=0.7)
        lift = 0.0
        while overlapping(bid) and lift < 0.6:   # start just clear of what is already placed
            lift += 0.01
            p.resetBasePositionAndOrientation(bid, (com + [0, 0.01 + lift, 0]).tolist(), [0, 0, 0, 1])
        upright = o["label"] in UPRIGHT
        for _ in range(int(a.seconds * 240)):
            p.stepSimulation()
            if upright:  # shoes, bottles, bags... stand the way they were seen: translate only
                pos_, _ = p.getBasePositionAndOrientation(bid)
                v, _ = p.getBaseVelocity(bid)
                p.resetBasePositionAndOrientation(bid, pos_, [0, 0, 0, 1])
                p.resetBaseVelocity(bid, v, [0, 0, 0])
        pos, quat = p.getBasePositionAndOrientation(bid)
        R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        shift = float(np.linalg.norm((np.array(pos) - com)[[0, 2]]))
        drop = float(com[1] - pos[1])
        tilt = float(np.degrees(np.arccos(np.clip(R[1, 1], -1, 1))))
        # fell off its support, ended up on top of something it was really under, or rolled over: where we saw it
        # beats a physics artefact — keep the fitted pose, fixed
        if shift > 0.4 or drop > 0.6 or drop < -0.15 or tilt > 45:
            p.removeBody(bid)
            body(parts, com, 0.0)
            rec.update(mass=round(mass, 3), dynamic=False, settle=f"kept at fitted pose (slide {shift:.2f} m, drop {drop:.2f} m, tilt {tilt:.0f}°)",
                       hulls=[np.round(pt.vertices, 4).tolist() for pt in parts])
            pinned += 1
        else:
            M = np.eye(4)
            M[:3, :3] = R
            M[:3, 3] = np.array(pos) - R @ com
            place(o["node"], M)
            # freeze it where it came to rest, so the next objects settle onto a stable scene
            p.removeBody(bid)
            moved_parts = [pt.copy().apply_transform(M) for pt in parts]
            body(moved_parts, np.array(pos), 0.0)
            rec.update(mass=round(mass, 3), settle=f"settled ({drop * 100:.0f} cm drop, {shift * 100:.0f} cm slide, {tilt:.0f}° tilt)",
                       hulls=[np.round(pt.vertices, 4).tolist() for pt in moved_parts])
            settled += 1
            o["bottom"] = round(float(sc.geometry[sc.graph[o["node"]][1]].bounds[0][1]), 3)
        phys.append(rec)

    sc.export(os.path.join(a.scene, "scene.glb"))
    json.dump({"gravity": [0, -9.81, 0], "bodies": phys,
               "shell": {"node": "room_shell"}}, open(os.path.join(a.scene, "physics.json"), "w"))
    man["physics"] = "physics.json"
    json.dump(man, open(os.path.join(a.scene, "scene.json"), "w"), indent=1)
    dyn = sum(b["dynamic"] for b in phys)
    print(f"[physics] {len(phys)} bodies: {dyn} movable ({settled} settled under gravity, {pinned} kept at their fitted pose), "
          f"{len(phys) - dyn} fixed ({snapped} snapped onto the floor); {sum(len(b['hulls']) for b in phys)} convex parts, "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
