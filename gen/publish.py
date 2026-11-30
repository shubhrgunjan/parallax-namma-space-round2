#!/usr/bin/env python3
"""
publish.py — package a milestone result as a space on the local Parallax server (shows up on the dashboard).

    python gen/publish.py m1 --space <base space id> --name "M1 · understanding"
    python gen/publish.py scene --scene-dir work/x/composed --name "M2 · ..."

m1:    the base space's splat + every understood object as a labelled place (zone = its footprint) and a wireframe
       box in the viewer (scene.json "objects"), mapped from the understanding frame into the splat scene's frame.
scene: upload an already built scene directory as-is.
"""

import argparse
import io
import json
import os
import shutil
import sys
import urllib.request
import zipfile

import numpy as np

HOME = os.path.expanduser("~/parallax")
CATEGORY = {"sofa": "item", "armchair": "item", "chair": "item", "ottoman": "item", "table": "item",
            "coffee table": "item", "bed": "item", "refrigerator": "facility", "stove": "facility", "sink": "facility",
            "counter": "facility", "cabinet": "facility", "wardrobe": "facility", "water dispenser": "facility",
            "washing machine": "facility", "ceiling fan": "facility", "light": "facility", "lamp": "facility"}


def api(method, path, data=None, raw=None, ctype="application/json"):
    port = open(os.path.join(HOME, "port")).read().strip()
    token = open(os.path.join(HOME, "token")).read().strip()
    body = raw if raw is not None else (json.dumps(data).encode() if data is not None else None)
    req = urllib.request.Request(f"http://localhost:{port}{path}", data=body, method=method,
                                 headers={"X-Namma-Token": token, "content-type": ctype})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read() or b"{}")


def upload_scene(scene_dir, name):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in os.listdir(scene_dir):
            z.write(os.path.join(scene_dir, f), f)
    sid = api("POST", "/api/spaces", {"name": name, "preset": "fast"})["id"]
    api("PUT", f"/api/spaces/{sid}/upload?filename=scene.zip", raw=buf.getvalue(), ctype="application/zip")
    api("POST", f"/api/spaces/{sid}/start")
    return sid


def box_to_build(o, M):
    """Understanding-world box -> splat-scene world (M = splatToWorld @ inv(world_from_vggt), similarity, Y-up)."""
    s = float(np.cbrt(abs(np.linalg.det(M[:3, :3]))))
    R = M[:3, :3] / s
    c = M[:3, :3] @ np.array(o["center"]) + M[:3, 3]
    axis = np.array([np.cos(o["yaw"]), 0, np.sin(o["yaw"])])
    a2 = R @ axis
    yaw = float(np.arctan2(a2[2], a2[0]))
    return c, np.array(o["size"]) * s, yaw


def m1(a):
    base = os.path.join(HOME, "spaces", a.space, "scene")
    graph = json.load(open(os.path.join(HOME, "work", a.space, "understand", "scene_graph.json")))
    manifest = json.load(open(os.path.join(base, "scene.json")))
    S2W = np.array(manifest["pipeline"]["splatToWorld"])
    T = np.array(graph["world_from_vggt"])
    M = S2W @ np.linalg.inv(T)
    out = os.path.join(HOME, "work", a.space, "publish_m1")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(base, out)
    pois, objs, seen = [], [], {}
    for o in graph["objects"] + [dict(x, id=f"arch{i:03d}") for i, x in enumerate(graph["architecture"])]:
        c, size, yaw = box_to_build(o, M)
        seen[o["label"]] = seen.get(o["label"], 0) + 1
        name = o["label"].capitalize() + (f" {seen[o['label']]}" if seen[o["label"]] > 1 else "")
        ca, sa = np.cos(yaw), np.sin(yaw)
        hx, hz = size[0] / 2, size[2] / 2
        corners = [[c[0] + ca * dx * hx - sa * dz * hz, c[2] + sa * dx * hx + ca * dz * hz]
                   for dx, dz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        objs.append({"id": o["id"], "label": o["label"], "name": name, "center": np.round(c, 3).tolist(),
                     "size": np.round(size, 3).tolist(), "yaw": round(yaw, 4), "arch": o["id"].startswith("arch")})
        if o["id"].startswith("arch"):
            continue
        pois.append({"id": o["id"], "name": name, "category": CATEGORY.get(o["label"], "item"),
                     "tags": [o["label"], o.get("detector_label", o["label"]), f"seen in {o['views']} views"],
                     "position": [round(float(c[0]), 3), 0.0, round(float(c[2]), 3)],
                     "zone": {"type": "polygon", "points": np.round(corners, 3).tolist()}})
    manifest["name"] = a.name
    manifest["objects"] = objs
    manifest["milestone"] = "M1"
    with open(os.path.join(out, "scene.json"), "w") as f:
        json.dump(manifest, f)
    with open(os.path.join(out, "pois.json"), "w") as f:
        json.dump(pois, f, indent=1)
    sid = upload_scene(out, a.name)
    print(f"published {len(pois)} objects + {len(objs) - len(pois)} doors/windows as space {sid}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("kind", choices=["m1", "scene"])
    ap.add_argument("--space")
    ap.add_argument("--scene-dir")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    if a.kind == "m1":
        m1(a)
    else:
        print("published as", upload_scene(a.scene_dir, a.name))


if __name__ == "__main__":
    sys.exit(main())
