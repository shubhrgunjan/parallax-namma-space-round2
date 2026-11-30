"""Export the web app with chosen spaces as plain static files, for a public, server-free link (Techfest judges
can't reach the Thor). The viewer already runs without a backend: it reads scenes/<id>/scene.json and the files
it lists, and the dashboard lists scenes/index.json.

    python scripts/export_static.py --scene twin-pexels-home-6a19 --scene twin-m7-cf84 --out ~/parallax/public
    # then upload --out to any static host (served from the site root)
"""
import argparse
import json
import os
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# what the viewer may load; edits.json carries 3D tweaks made in the viewer
FILES = ("scene.json", "scene.splat", "scene.ply", "quality.json", "nav.json", "pois.json", "floorplan.png", "scene.glb", "physics.json",
         "edits.json", "nav_preview.png")


def compress_glb(src, dst):
    """Web Viewer Performance: meshopt geometry + WebP textures at <= 1024 px, ~7x smaller (a home: 61 -> 8 MB).
    Nodes are kept as they are (no join/flatten): the viewer picks, labels and edits objects by node name. The viewer
    decodes meshopt (GLTFLoader.setMeshoptDecoder)."""
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.1.1", "optimize", src, dst, "--compress", "meshopt",
                    "--texture-compress", "webp", "--texture-size", "1024", "--simplify", "false", "--instance", "false",
                    "--join", "false", "--flatten", "false", "--palette", "false"], check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene", action="append", required=True, help="space id (repeat for several)")
    ap.add_argument("--spaces", default=os.environ.get("NAMMA_SPACES_DIR", os.path.expanduser("~/parallax/spaces")))
    ap.add_argument("--dist", default=os.path.join(ROOT, "web", "dist"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-glb", action="store_true", help="leave out scene.glb (twin spaces show the splat)")
    ap.add_argument("--no-compress", action="store_true", help="publish scene.glb as built (no meshopt/WebP)")
    ap.add_argument("--api", default=os.environ.get("PARALLAX_PUBLIC_API", ""),
                    help="the backend's public address (parallax funnel on), e.g. https://agx-thor.<tailnet>.ts.net:8443; "
                         "empty: a view-only site")
    a = ap.parse_args()
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    shutil.copytree(a.dist, a.out)
    index = []
    for sid in a.scene:
        src = os.path.join(a.spaces, sid, "scene")
        manifest = json.load(open(os.path.join(src, "scene.json")))
        dst = os.path.join(a.out, "scenes", sid)
        os.makedirs(dst)
        size = 0
        for f in FILES:
            if f == "scene.glb" and a.no_glb and manifest.get("splat"):
                continue
            if not os.path.exists(os.path.join(src, f)):
                continue
            if f == "scene.glb" and not a.no_compress:
                compress_glb(os.path.join(src, f), os.path.join(dst, f))
            else:
                shutil.copy(os.path.join(src, f), dst)
            size += os.path.getsize(os.path.join(dst, f))
        meta = {}
        if os.path.exists(os.path.join(a.spaces, sid, "meta.json")):
            meta = json.load(open(os.path.join(a.spaces, sid, "meta.json")))
        pois = json.load(open(os.path.join(src, "pois.json"))) if os.path.exists(os.path.join(src, "pois.json")) else []
        # sample: read-only in the dashboard and viewer (no edits, no rebuild)
        index.append({"id": sid, "name": meta.get("name") or manifest.get("name") or sid, "sample": True,
                      "ready": True, "pois": len(pois), "objects": len(manifest.get("assets") or []),
                      "splats": (manifest.get("pipeline") or {}).get("splats")})
        print(f"{sid}: {size / 1e6:.1f} MB")
    json.dump(index, open(os.path.join(a.out, "scenes", "index.json"), "w"), indent=1)
    if a.api:                                   # the site's live features (dashboard, uploads, builds) use this backend
        # only the exported spaces are listed from the backend (it also holds test runs and half-built jobs)
        json.dump({"api": a.api.rstrip("/"), "spaces": a.scene}, open(os.path.join(a.out, "config.json"), "w"))
    # Vercel: one exported page per route serves every space id (as server/app.py does); clean URLs (/viewer -> .html)
    json.dump({"cleanUrls": True, "rewrites": [
        {"source": "/spaces/:id/layout", "destination": "/spaces/_/layout"},
        {"source": "/spaces/:id", "destination": "/spaces/_"}]}, open(os.path.join(a.out, "vercel.json"), "w"), indent=1)
    print(f"wrote {a.out} ({len(index)} spaces)")


if __name__ == "__main__":
    main()
