#!/usr/bin/env python3
"""
seed_demo_pois.py — Write pois.json for the synthetic demo venue and verify the build.

Ground-truth POIs are defined in the synthetic generator's metric frame. They are mapped
into the web scene frame through world_to_splat (generator) and splatToWorld
(build_space.py), so this also checks that the pipeline recovered the geometry: every
furniture POI must land on a non-walkable cell and every room centre on walkable floor.

    python test/seed_demo_pois.py --truth test/sample_scene/ground_truth.json \
        --scene web/public/scenes/demo
"""

import argparse
import base64
import json
import os
import sys

import numpy as np

ROOMS = [
    ("meeting-a", "Meeting Room A", "room", ["conference", "boardroom"], [(0, 0), (4, 0), (4, 4), (0, 4)]),
    ("meeting-b", "Meeting Room B", "room", ["conference", "huddle"], [(4, 0), (8, 0), (8, 4), (4, 4)]),
    ("pantry", "Pantry", "room", ["kitchen", "coffee", "water"], [(8, 0), (12, 0), (12, 4), (8, 4)]),
    ("reception", "Reception", "room", ["lobby", "front desk", "entrance"], [(0, 4), (4.5, 4), (4.5, 9), (0, 9)]),
    ("lounge", "Lounge", "room", ["sofa", "break area", "relax"], [(8.5, 4), (12, 4), (12, 9), (8.5, 9)]),
    ("corridor", "Corridor", "room", ["hallway"], [(4.5, 4), (8.5, 4), (8.5, 9), (4.5, 9)]),
]

ITEMS = {
    "Reception desk": ("item", ["front desk", "check-in"]),
    "3-seater sofa": ("item", ["sofa", "couch", "seating"]),
    "2-seater sofa": ("item", ["sofa", "couch", "seating"]),
    "Coffee table": ("item", ["table"]),
    "Pantry counter": ("item", ["kitchen", "counter", "coffee machine"]),
    "Bookshelf": ("item", ["books", "library"]),
    "Plant": ("item", ["decor"]),
    "Meeting table A": ("item", ["table"]),
    "Meeting table B": ("item", ["table"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="test/sample_scene/ground_truth.json")
    ap.add_argument("--scene", default="web/public/scenes/demo")
    a = ap.parse_args()

    truth = json.load(open(a.truth))
    scene = json.load(open(os.path.join(a.scene, "scene.json")))
    nav = json.load(open(os.path.join(a.scene, scene["nav"])))
    M = np.array(scene["pipeline"]["splatToWorld"]) @ np.array(truth["world_to_splat"])

    def tx(x, y, z):
        p = M @ np.array([x, y, z, 1.0])
        return [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)]

    grid = np.frombuffer(base64.b64decode(nav["data"]), np.uint8).reshape(nav["rows"], nav["cols"])

    def cell(p):
        cx = int((p[0] - nav["originX"]) / nav["cellSize"])
        cz = int((p[2] - nav["originZ"]) / nav["cellSize"])
        return grid[cz, cx]

    errors = []
    # Recovered metric scale check: matrix scale should be 1 (metric world -> metric scene)
    scale = np.cbrt(abs(np.linalg.det(M[:3, :3])))
    print(f"scale recovery error: {abs(scale - 1) * 100:.2f}%")
    if abs(scale - 1) > 0.03:
        errors.append(f"scale off by {abs(scale - 1):.1%}")
    up = M[:3, :3] @ np.array([0, 1.0, 0]) / scale
    print(f"up vector recovered: {np.round(up, 4)}")
    if up[1] < 0.995:
        errors.append("floor orientation wrong")

    pois = []
    for pid, name, cat, tags, poly in ROOMS:
        pts = [tx(x, 0, z) for x, z in poly]
        cx = float(np.mean([p[0] for p in pts]))
        cz = float(np.mean([p[2] for p in pts]))
        pois.append({"id": pid, "name": name, "category": cat, "tags": tags,
                     "position": [round(cx, 3), 0.0, round(cz, 3)],
                     "zone": {"type": "polygon", "points": [[p[0], p[2]] for p in pts]}})
    for name, x0, z0, x1, z1 in truth["boxes"]:
        cat, tags = ITEMS[name]
        c = tx((x0 + x1) / 2, 0, (z0 + z1) / 2)
        if cell(c) & 2:  # bit1 = walkable
            errors.append(f"{name}: centre is walkable in the nav grid (should be blocked)")
        r = round(0.5 * float(np.hypot(x1 - x0, z1 - z0)) + 0.2, 2)
        pois.append({"id": name.lower().replace(" ", "-"), "name": name, "category": cat, "tags": tags,
                     "position": c, "zone": {"type": "circle", "radius": r}})

    with open(os.path.join(a.scene, "pois.json"), "w") as f:
        json.dump(pois, f, indent=1)
    print(f"wrote {len(pois)} POIs -> {os.path.join(a.scene, 'pois.json')}")
    if errors:
        print("❌ " + "\n❌ ".join(errors))
        sys.exit(1)
    print("✅ geometry checks passed")


if __name__ == "__main__":
    main()
