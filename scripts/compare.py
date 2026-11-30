#!/usr/bin/env python3
"""compare.py — the built scene rendered from the exact cameras of real video frames, side by side with the frames.
The honest accuracy check: if the layout is right, every object sits where it does in the video.

    python scripts/compare.py --processed work/x/processed --understand work/x/understand --scene work/x/composed/scene.glb \
        --out compare.jpg [--n 6]
"""
import argparse
import json
import os
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gen"))
import geometry as G  # noqa: E402
import render as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--understand", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--frames", help="comma-separated frame names (default: spread over the walkthrough)")
    a = ap.parse_args()
    g = json.load(open(os.path.join(a.understand, "scene_graph.json")))
    T = np.array(g["world_from_vggt"])
    s = np.cbrt(np.linalg.det(T[:3, :3]))
    Rn = T[:3, :3] / s
    _, frames = G.load_dataset(a.processed)
    sc = trimesh.load(a.scene)
    keep = trimesh.Scene()
    for n in sc.graph.nodes_geometry:                      # no ceiling (it would hide everything from high cameras)
        if not n.startswith("room_ceiling") and not n.startswith("room_lights"):
            M, gg = sc.graph[n]
            keep.add_geometry(sc.geometry[gg], node_name=n, transform=M)
    pick = [f for f in frames if a.frames and f["name"] in a.frames.split(",")] or \
        [frames[int(i)] for i in np.linspace(0, len(frames) - 1, a.n + 2)[1:-1]]
    tiles = []
    for fr in pick:
        K = fr["K"]
        iw, ih = 2 * K[0, 2], 2 * K[1, 2]
        c2w = np.eye(4)
        c2w[:3, :3] = Rn @ fr["c2w"][:3, :3]
        c2w[:3, 3] = G.apply(T, fr["c2w"][:3, 3][None])[0]
        c2w[:3, 1:3] *= -1                                 # OpenCV -> OpenGL camera
        view = np.linalg.inv(c2w)
        fovy = np.degrees(2 * np.arctan(ih / 2 / K[1, 1]))
        H = 360
        W = int(H * iw / ih)
        img = R.render(keep, view, R.perspective(fovy, iw / ih, 0.05, 60), (H, W), bg=(0.12, 0.12, 0.14))
        vid = Image.open(fr["path"]).convert("RGB").resize((W, H))
        tile = Image.new("RGB", (2 * W + 6, H), (13, 14, 17))
        tile.paste(vid, (0, 0))
        tile.paste(Image.fromarray(img[..., :3]), (W + 6, 0))
        ImageDraw.Draw(tile).text((8, 6), f"{fr['name']}  video | built", fill=(255, 255, 0))
        tiles.append(tile)
    cols = 1 if len(tiles) < 3 else 2
    tw, th = tiles[0].size
    S = Image.new("RGB", (cols * tw, th * ((len(tiles) + cols - 1) // cols)), (13, 14, 17))
    for i, t in enumerate(tiles):
        S.paste(t, ((i % cols) * tw, (i // cols) * th))
    S.save(a.out, quality=85)
    print(f"wrote {a.out} ({len(tiles)} views)")


if __name__ == "__main__":
    main()
