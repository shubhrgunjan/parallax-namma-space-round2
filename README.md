# Parallax

DEVLOX, TM-2A98A01FC29 · Namma Space Round 2

Parallax trains a photographic Gaussian splat from phone footage and serves it
with a browser walkthrough, point-of-interest labels, a minimap and
obstacle-aware routing. The submitted workflow uses the `photo_quality`
preset and trains from the supplied capture with COLMAP camera poses.

## Run the interface and API

Install Python 3.12 and a Node version supported by the lockfile (Node 22
recommended). From the repository root:

```bash
cd web
npm ci
npm run build
cd ..
bash start.sh
```

Open http://localhost:8000. The API dependencies are in
`server/requirements.txt`. The app can serve existing scene assets without a
training GPU. The sample in `test/fixtures` is a small navigation test fixture.

## Train from a capture

The GPU worker needs FFmpeg, COLMAP, CUDA-compatible PyTorch, Nerfstudio and
gsplat. On a Jetson AGX Thor, running `bash thor/setup_thor.sh` installs the
photographic toolchain. Source `~/parallax/activate.sh` after setup, change to
the checkout, and run `python -m uvicorn server.app:app --port 8000`.

The dashboard has additional presets. To select the exact Round 2 preset,
create, upload and start a build through the API:

```bash
capture=./your-phone-capture.mp4
api=http://localhost:8000
sid=$(curl --fail-with-body -sS -X POST "$api/api/spaces" \
  -H 'Content-Type: application/json' \
  -d '{"name":"Round 2 capture","preset":"photo_quality","review":false}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl --fail-with-body -sS -X PUT \
  "$api/api/spaces/$sid/upload?filename=capture.mp4" --data-binary "@$capture"
curl --fail-with-body -sS -X POST "$api/api/spaces/$sid/start"
```

Watch progress in the dashboard and open `/spaces/<id>` when the scene is
ready. Use WASD and mouse look to walk through, and click a POI or use search
to find a destination. Validate the occupancy grid and scale for the scene
before claiming collision or route accuracy. For a deployment, configure the
backend origin and operator token via environment variables. The judge UI can
display exported assets locally using Spark. A configured Thor renderer can
stream frames.

## Checks

```bash
python -m unittest discover -s test -p 'test_photo_pipeline.py'
cd web
npm test
```

## Credits

- [FFmpeg](https://ffmpeg.org/legal.html) for video decoding, LGPL/GPL depending on the build.
- [COLMAP](https://github.com/colmap/colmap) for camera reconstruction, BSD-3-Clause.
- [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio) and [gsplat](https://github.com/nerfstudio-project/gsplat) for splat training and export, Apache-2.0.
- [PyTorch](https://github.com/pytorch/pytorch), [NumPy](https://github.com/numpy/numpy), and [SciPy](https://github.com/scipy/scipy) for tensor and numerical processing, BSD-3-Clause.
- [OpenCV](https://github.com/opencv/opencv) for image processing, Apache-2.0.
- [Three.js](https://github.com/mrdoob/three.js), [Spark](https://github.com/sparkjsdev/spark), [Next.js](https://github.com/vercel/next.js), [React](https://github.com/facebook/react), [FastAPI](https://github.com/fastapi/fastapi), and [shadcn/ui](https://github.com/shadcn-ui/ui) for rendering and application code, MIT.
- [Pillow](https://github.com/python-pillow/Pillow) for previews, HPND. See the dependency manifests and installed packages for transitive notices.

## PAIR Lab viewer

The production [PAIR Lab walkthrough](https://parallax-showcase-three.vercel.app/spaces/pair-lab-high-quality-walkthrough-db31)
serves its full-detail SPZ, navigation grid, POI list and original-capture object
references from the same static web origin. The scene manifest sets
`standalone: true`, so the viewer renders locally without contacting the GPU
worker or API. The loading screen distinguishes the file transfer from
scene preparation and first-frame drawing. The download watchdog resets when
new bytes arrive. The viewer opens in High detail on desktop and Balanced on
small screens, with the saved choice taking precedence. The PAIR Lab manifest
uses `walkthroughPreview` to link to its static photo walkthrough during load
and on error.

The published scene uses source-camera reconstruction, a short motion-masked
refinement and visibility-aware cleanup. Capture-based object tags keep separate
visual anchors and walkable approach points. `Find objects` exposes the tags
and reference crops. Directions use the occupancy grid and end at the
approach point. The grid and distances are inferred in reconstruction units.

To host another scene with the same viewer, build `web/dist`, serve it from
the site root, write the scene files under `scenes/<id>/` and route
`/spaces/<id>` to `/spaces/_`. In `scene.json`, use relative asset URLs and set
`standalone: true`. A POI can include `position: [x,y,z]`, `approach: [x,z]`
and `photo` pointing to a capture crop relative to the scene manifest.
