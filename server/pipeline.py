#!/usr/bin/env python3
"""
pipeline.py — the Parallax reconstruction pipeline (one implementation, used by
both the web backend and the command line).

    capture (video | folder/zip of photos | .ply splat)
      1. frames     FFmpeg samples the video
      2. sharpness  keep the sharpest frame in each time window (Laplacian variance)
      3. poses      COLMAP structure-from-motion (via nerfstudio's ns-process-data)
      4. train      3D Gaussian Splatting (nerfstudio splatfacto)            ← needs CUDA GPU
      5. export     splat.ply
      6. space      build_space.py: metric scale, floor, walls, nav grid, web splat

Every stage skips itself when its output already exists, so a failed or interrupted
job resumes where it stopped.

CLI:  python server/pipeline.py capture.mp4 --scene my_home --name "My Home" [--preset fast]
"""

import argparse
import json

import numpy as np
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")

STAGES = [
    ("frames", "Extract frames"),
    ("sharpness", "Pick sharp frames"),
    ("poses", "Camera poses (VGGT / COLMAP)"),
    ("understand", "Layout engineer: plan every object + observed walls"),
    ("objects", "Build objects to plan + verify against the video"),
    ("physics", "Physics"),
    ("train", "Train Gaussian splats"),
    ("export", "Export splat"),
    ("space", "Build navigable space"),
]
SPLAT_STAGES = {"train", "export"}
CLEAN_STAGES = {"understand", "objects", "physics"}
GEN = os.path.join(ROOT, "gen")
GENV_SH = os.environ.get("PARALLAX_GENV", os.path.expanduser("~/parallax/genv.sh"))
# PARALLAX_QUALITY=fast (default) builds within the ~10 min budget (docs/fast-build-plan.md). accurate turns on
# the slow accuracy round: DA3-GIANT poses, 240 keyframes, tiled small-object detection, the surface audit agent,
# 1536³ thin parts and building loose clutter. gen/ scripts read the same variable (inherited by _run).
ACCURATE = os.environ.get("PARALLAX_QUALITY", "fast") == "accurate"
# The clean preset builds a WORLD (2026-10-15): every object its own mesh, measured from the video and textured from
# it, with per-object physics; no object generation in the critical path (gen/plan_scene.py --world). Generated
# meshes only for objects the video didn't see well enough ("needs_mesh"), via "Rebuild from layout".
# PARALLAX_SPLAT=1 also trains a Gaussian splat view (the October hybrid experiment; off: it is not separable into
# objects and its GPU time slowed the layout by ~120 s).
HYBRID = os.environ.get("PARALLAX_SPLAT", "0") == "1"


def hybrid(work):
    """The splat view is on for this space: the "twin" preset (Techfest Namma Space: a photoreal splat you walk
    through, over the measured plan for POIs, search, paths and colliders; no object generation), or PARALLAX_SPLAT=1
    for every space. The run marks the work dir so later stages and rebuilds agree."""
    return HYBRID or os.path.exists(os.path.join(work, "twin"))

PRESETS = {
    # iterations, densify_grad_thresh, stop_split_at, cull_scale_thresh, max frames for COLMAP
    # max_side: frames are downscaled before COLMAP — CPU SIFT time scales with pixel count,
    # and 3DGS on a T4 gains little from more than ~1-1.6k px.
    "fast": dict(iters=7000, densify=0.0004, stop_split=5000, cull_scale=0.3, max_frames=200, max_side=1024,
                 fps=4.0, vggt_frames=160, gs_iters=10000, gs_cap=800_000),
    "refined": dict(iters=35000, densify=0.0005, stop_split=25000, cull_scale=0.3, max_frames=1000, max_side=3840,
                    fps=5.0, vggt_frames=240, gs_iters=35000, gs_cap=3_500_000,
                    trainer="splatfacto-big", photo=True),
    # compositional: understand the room, then build it from clean labelled meshes with physics (no splats)
    "clean": dict(iters=0, densify=0, stop_split=0, cull_scale=0, max_frames=200, max_side=1600,
                  fps=8.0, vggt_frames=240 if ACCURATE else 160, gs_iters=7000 if ACCURATE else 3000, gs_cap=800_000,
                  gs_init="sparse", gs_side=1024),
}
# twin: the clean pipeline with the splat view on and nothing generated (see hybrid()). The splat is the whole view
# here, so it gets a real budget: the clean settings left a bedroom at ~90k splats (MCMC grows 5 % per refine, so
# 3000 steps from a ~60k sparse cloud never nears the cap) and 1024 px threw away the 1600 px frames' detail.
PRESETS["twin"] = dict(PRESETS["clean"], gs_iters=7000, gs_cap=1_500_000, gs_side=1600, gs_refine_every=50)
PRESETS["photo_detail"] = dict(PRESETS["refined"], iters=50000, gs_iters=50000,
                               gs_cap=8_000_000, densify=0.00025, stop_split=35000)
# Large indoor captures use the validated pilot's full selected image scale,
# compensated renderer and longer growth, with a bounded library-scale budget.
PRESETS["photo_quality"] = dict(PRESETS["refined"], train_downscale=2,
                                 resolution_downscales=0, rasterize_mode="antialiased",
                                 stop_split=20000, gs_cap=5_000_000, walk_proxy=True)

# vggt_frames: frames given to VGGT (it sees the whole sequence at once; memory grows with the count)
# gs_iters / gs_cap: geometry-aware trainer (scripts/train_splat.py) steps and splat budget
# gs_init / gs_side (hybrid): how the splat starts and the image size it trains at. Measured on the M7 cameras
# (Thor, 1024 px, held-out PSNR, 2026-10-15): sparse 3000 steps 160 s 23.56 dB · sparse 7000 510 s 24.07 dB ·
# dense-from-depth 3000 229 s 22.31 dB (more splats from the start = slower steps, and VGGT's low-res depth puts
# them slightly off the surface). Fast mode: sparse, 3000 steps.

# Square pixels, centred principal point, one radial term. OPENCV (independent fx/fy + 4 distortion terms)
# is under-constrained on low-parallax phone video: COLMAP "explains" it with fy = 1.5-12x fx and bends the
# room into a bowl while the reprojection error still looks perfect.
CAMERA_MODEL = "SIMPLE_RADIAL"

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


class PipelineError(RuntimeError):
    pass


class ReviewNeeded(Exception):
    """The plan is ready and the space asked for a human review before anything is built."""


class Cancelled(PipelineError):
    pass


def capabilities():
    """What this machine can run. Training needs an NVIDIA GPU + nerfstudio."""
    have = {t: shutil.which(t) is not None for t in ("ffmpeg", "ffprobe", "colmap", "ns-train", "nvidia-smi")}
    return {
        "tools": have,
        "canReconstruct": all(have.values()),   # video/photos -> splat
        "canBuildSpace": True,                  # splat -> navigable scene (numpy only)
    }


def input_kind(path):
    if os.path.isdir(path):
        return "images"
    ext = os.path.splitext(path)[1].lower()
    if ext in VIDEO_EXT:
        return "video"
    if ext == ".ply":
        return "ply"
    if ext == ".zip":
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        if any(n.endswith("scene.json") for n in names):
            return "scene_zip"
        if any(os.path.splitext(n)[1].lower() in IMAGE_EXT for n in names):
            return "images_zip"
        raise PipelineError("Zip contains neither photos nor a Parallax scene")
    raise PipelineError(f"Unsupported file type '{ext}'. Use a video, a zip of photos, a .ply splat or a scene zip")


class ConsoleReporter:
    """Default reporter for CLI use; the server passes one that updates job.json."""

    def stage(self, key, state, detail=""):
        label = dict(STAGES).get(key, key)
        print(f"\n━━━ {label}: {state} {detail}".rstrip(), flush=True)

    def progress(self, key, frac, detail=""):
        pass

    def log(self, line):
        print(line, flush=True)


def cancel_process(proc, grace=10):
    """Stop only this job's tool group, escalating if SIGTERM is ignored."""
    import signal
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    def escalate():
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    threading.Thread(target=escalate, daemon=True).start()


def _run(cmd, reporter, key, parse=None, cwd=None, env=None, stall_timeout=None):
    """Run a subprocess, streaming its output into the log and progress parser."""
    reporter.log("$ " + " ".join(str(c) for c in cmd))
    e = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", PYTHONUNBUFFERED="1")
    if env:
        e.update(env)
    if getattr(reporter, "cancel_requested", False):
        raise Cancelled("Cancelled")
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            cwd=cwd, env=e, text=True, bufsize=1, errors="replace", start_new_session=True)
    # every running tool is tracked (hybrid builds run two at once), so cancel stops them all
    procs = getattr(reporter, "procs", None)
    if procs is None:
        procs = reporter.procs = set()
    procs.add(proc)
    reporter.proc = proc
    last_progress = [time.monotonic(), -1.0]
    stop_watch = threading.Event()
    stalled = [False]

    def watch_progress():
        import signal
        while not stop_watch.wait(min(10, stall_timeout / 2)):
            if proc.poll() is not None:
                return
            if time.monotonic() - last_progress[0] > stall_timeout:
                stalled[0] = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return

    watch = threading.Thread(target=watch_progress, daemon=True) if stall_timeout else None
    if watch:
        watch.start()
    tail = []
    buf = ""
    while True:
        ch = proc.stdout.read(1)
        if not ch:
            break
        if ch in "\r\n":  # tqdm/rich redraw with \r: treat as line ends
            line = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", buf).strip()
            buf = ""
            if not line:
                continue
            tail = (tail + [line])[-40:]
            if parse:
                frac = parse(line)  # None: log it · False: drop it · float: progress
                if frac is False:
                    continue
                if frac is not None:
                    if frac > last_progress[1]:
                        last_progress[:] = [time.monotonic(), frac]
                    reporter.progress(key, max(0.0, min(1.0, frac)), line[:120])
                    continue  # progress lines are noisy; keep them out of the log
            reporter.log(line)
        else:
            buf += ch
    code = proc.wait()
    proc.stdout.close()
    stop_watch.set()
    if watch:
        watch.join(timeout=1)
    procs.discard(proc)
    reporter.proc = next(iter(procs), None)
    if getattr(reporter, "cancel_requested", False):
        raise Cancelled("Cancelled")
    if stalled[0]:
        raise PipelineError(f"Training made no step progress for {stall_timeout / 60:.0f} minutes. "
                            "Stopped its process group; Resume uses the latest saved checkpoint.")
    if code != 0:
        hint = (" — terminated by SIGKILL; check host memory limits and system logs before retrying"
                if code in (-9, 137) else "")
        raise PipelineError(f"{os.path.basename(str(cmd[0]))} failed (exit {code}){hint}:\n" + "\n".join(tail[-12:]))


# ── stages ─────────────────────────────────────────────────────────────────────

def _preview(work_dir, name, img):
    """Write a live-view image (numpy BGR) for the dashboard, atomically."""
    import cv2
    d = os.path.join(work_dir, "preview")
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".{name}")
    cv2.imwrite(tmp + ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    os.replace(tmp + ".jpg", os.path.join(d, name))


def _contact_sheet(paths, cols=8, width=1400):
    import cv2
    import numpy as np
    paths = paths[:: max(1, len(paths) // 48)][:48]
    cw = width // cols
    tiles = []
    for p in paths:
        im = cv2.imread(p)
        if im is None:
            continue
        tiles.append(cv2.resize(im, (cw, round(im.shape[0] * cw / im.shape[1]))))
    if not tiles:
        return None
    th = tiles[0].shape[0]
    tiles = [cv2.resize(t, (cw, th)) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 245))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def _poses_preview(processed_dir, size=900):
    """Top view of the reconstruction: points coloured by the photos, camera path in red."""
    import numpy as np
    with open(os.path.join(processed_dir, "transforms.json")) as f:
        meta = json.load(f)
    c2w = np.array([fr["transform_matrix"] for fr in meta["frames"]])
    cams = c2w[:, :3, 3]
    up = c2w[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    fwd = -c2w[:, :3, 2].mean(0)
    fwd -= fwd @ up * up
    fwd /= np.linalg.norm(fwd) + 1e-9
    side = np.cross(fwd, up)
    pts, cols = np.zeros((0, 3)), np.zeros((0, 3))
    ply = meta.get("ply_file_path")
    if ply and os.path.exists(os.path.join(processed_dir, ply)):
        sys.path.insert(0, SCRIPTS)
        from gsio import read_ply
        v = read_ply(os.path.join(processed_dir, ply))
        pts = np.stack([v["x"], v["y"], v["z"]], 1)
        cols = np.stack([v["red"], v["green"], v["blue"]], 1) if "red" in v.dtype.names else np.full_like(pts, 128)
        h = pts @ up
        keep = h < np.percentile(h, 70)  # drop the ceiling so the floor plan shows
        pts, cols = pts[keep], cols[keep]
    xy = np.concatenate([pts, cams]) @ np.stack([side, fwd], 1)
    lo, hi = np.percentile(xy, 1, 0), np.percentile(xy, 99, 0)
    s = (size - 40) / max(hi - lo)
    img = np.full((size, size, 3), 250, np.uint8)
    q = ((xy - lo) * s + 20).astype(int)
    q[:, 1] = size - 1 - q[:, 1]
    ok = (q >= 0).all(1) & (q < size).all(1)
    n = len(pts)
    img[q[:n][ok[:n], 1], q[:n][ok[:n], 0]] = cols[ok[:n]][:, ::-1]
    import cv2
    path = q[n:]
    for a, b in zip(path[:-1], path[1:]):
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (40, 40, 220), 1, cv2.LINE_AA)
    for c in path:
        cv2.circle(img, tuple(int(v) for v in c), 2, (40, 40, 220), -1)
    cv2.putText(img, f"{len(cams)} cameras, {len(pts):,} points (top view)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (60, 60, 60), 1, cv2.LINE_AA)
    return img


def stage_frames(video, frames_dir, fps, r):
    incomplete = os.path.join(frames_dir, ".extracting")
    if os.path.isdir(frames_dir) and os.listdir(frames_dir) and not os.path.exists(incomplete):
        return "skipped"
    os.makedirs(frames_dir, exist_ok=True)
    if os.path.exists(incomplete):
        for filename in os.listdir(frames_dir):
            if os.path.splitext(filename)[1].lower() in IMAGE_EXT:
                os.remove(os.path.join(frames_dir, filename))
    open(incomplete, "w").close()
    try:
        dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                             "-of", "csv=p=0", video], text=True).strip())
    except Exception:
        dur = 0
    pat = re.compile(r"out_time_us=(\d+)")

    def parse(line):  # ffmpeg -progress emits key=value lines
        m = pat.match(line)
        if m:
            return int(m.group(1)) / 1e6 / dur if dur else False
        return False if re.match(r"^[a-z_0-9]+=", line) else None

    _run(["ffmpeg", "-loglevel", "error", "-progress", "pipe:1", "-i", video, "-vf", f"fps={fps}",
          "-q:v", "2", os.path.join(frames_dir, "frame_%05d.jpg")], r, "frames", parse=parse)
    n = sum(os.path.splitext(f)[1].lower() in IMAGE_EXT for f in os.listdir(frames_dir))
    if n < 20:
        raise PipelineError(f"Only {n} frames extracted — the video is too short (need ≥ 20 s)")
    os.remove(incomplete)
    return f"{n} frames"


def motion_window_bounds(motion, count):
    """Return disjoint nonempty windows, even when motion quantiles coincide."""
    count = min(count, len(motion))
    if not count:
        return [0]
    cum = np.cumsum(np.asarray(motion) + 0.15 * (np.median(motion) + 1e-3))
    edges = np.searchsorted(cum, np.linspace(0, cum[-1], count + 1)[1:-1])
    bounds = [0]
    for k, edge in enumerate(edges, 1):
        bounds.append(max(bounds[-1] + 1, min(int(edge), len(motion) - count + k)))
    return bounds + [len(motion)]


def stage_sharpness(frames_dir, clean_dir, max_frames, min_sharpness, r, max_side=1600):
    """Split the sequence into max_frames windows and keep the sharpest frame of each.

    Better than a global threshold: every part of the walk stays covered (COLMAP needs
    continuity) while blurry frames lose to their neighbours.
    """
    incomplete = os.path.join(clean_dir, ".selecting")
    if os.path.isdir(clean_dir) and os.listdir(clean_dir) and not os.path.exists(incomplete):
        selection_path = os.path.join(os.path.dirname(clean_dir), "selected_frames.json")
        if os.path.isfile(selection_path):
            with open(selection_path) as stream:
                cached_selection = json.load(stream)
            sources = [entry["source"] for entry in cached_selection]
            if len(set(sources)) != len(sources):
                raise PipelineError("Cached frame selection contains repeated source images. "
                                    "Recover unique views and their cameras before training this capture.")
        return "skipped"
    os.makedirs(clean_dir, exist_ok=True)
    if os.path.exists(incomplete):
        for filename in os.listdir(clean_dir):
            if os.path.splitext(filename)[1].lower() in IMAGE_EXT:
                os.remove(os.path.join(clean_dir, filename))
    open(incomplete, "w").close()
    import cv2  # lazy: only needed on the GPU machine
    files = sorted(f for f in os.listdir(frames_dir) if os.path.splitext(f)[1].lower() in IMAGE_EXT)
    if not files:
        raise PipelineError("No images found")
    scores, motion, prev = [], [], None
    for i, f in enumerate(files):
        img = cv2.imread(os.path.join(frames_dir, f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            scores.append(0.0)
            motion.append(0.0)
            continue
        h, w = img.shape
        s = 640 / max(h, w)
        small = cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img
        scores.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
        # how far the view moved since the previous frame (median optical flow on a thumbnail)
        tiny = cv2.resize(small, (160, int(160 * small.shape[0] / small.shape[1])))
        if prev is not None and prev.shape == tiny.shape:
            flow = cv2.calcOpticalFlowFarneback(prev, tiny, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            motion.append(float(np.median(np.linalg.norm(flow, axis=2))))
        else:
            motion.append(0.0)
        prev = tiny
        if i % 10 == 0:
            r.progress("sharpness", i / len(files), f"{i}/{len(files)} frames scored")
    os.makedirs(clean_dir, exist_ok=True)
    n = min(max_frames, len(files))
    # windows of equal camera MOTION (not equal time): fast pans get more keyframes, standing still fewer, so the
    # whole walk is covered with steady overlap; the sharpest frame of each window is kept
    # Fast motion can put several quantiles on the same source frame. Enforce
    # nonempty, disjoint windows so no source image is selected more than once.
    bounds = motion_window_bounds(motion, n)
    kept, selection = 0, []
    for k in range(n):
        lo, hi = bounds[k], max(bounds[k] + 1, bounds[k + 1])
        if lo >= len(files):
            break
        best = max(range(lo, hi), key=lambda i: scores[i])
        if scores[best] >= min_sharpness:
            img = cv2.imread(os.path.join(frames_dir, files[best]))
            h, w = img.shape[:2]
            if max(h, w) > max_side:
                s = max_side / max(h, w)
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(clean_dir, f"img_{kept:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            selection.append({"image": f"img_{kept:05d}.jpg", "source": files[best], "sharpness": scores[best]})
            kept += 1
    r.log(f"kept {kept} of {len(files)} frames, resized to ≤{max_side}px (median sharpness {sorted(scores)[len(scores) // 2]:.0f})")
    sheet = _contact_sheet([os.path.join(clean_dir, f) for f in sorted(os.listdir(clean_dir))])
    if sheet is not None:
        _preview(os.path.dirname(clean_dir), "frames.jpg", sheet)
    if kept < 20:
        raise PipelineError(f"Only {kept} sharp frames — re-capture more slowly (see SOP)")
    with open(os.path.join(os.path.dirname(clean_dir), "selected_frames.json"), "w") as f:
        json.dump(selection, f, indent=1)
    os.remove(incomplete)
    return f"{kept} sharp frames"


def _pycolmap_sfm(clean_dir, processed_dir, matching, r):
    """SfM with pycolmap: SIFT extraction + matching on the GPU (pycolmap-cuda12), mapping on CPU.

    Writes the largest reconstruction to <processed>/colmap/sparse/0 and returns its size,
    or raises if pycolmap is missing / has no CUDA (caller falls back to the colmap CLI).
    """
    import pycolmap

    if matching == "sequential_transitive":
        raise RuntimeError("photographic reconstruction uses COLMAP CLI sequential + transitive matching")

    cuda = bool(getattr(pycolmap, "has_cuda", False))
    if not cuda and os.environ.get("NAMMA_PYCOLMAP_CPU") != "1":
        raise RuntimeError("pycolmap has no CUDA support")
    dev = pycolmap.Device.cuda if cuda else pycolmap.Device.auto
    r.log(f"pycolmap {pycolmap.__version__} · SIFT on {'GPU (CUDA)' if cuda else 'CPU'}")
    colmap_dir = os.path.join(processed_dir, "colmap")
    shutil.rmtree(colmap_dir, ignore_errors=True)
    os.makedirs(colmap_dir)
    db = os.path.join(colmap_dir, "database.db")
    n = len(os.listdir(clean_dir))

    def call(fn, *args, **kw):
        """Call a pycolmap function, dropping keyword args this pycolmap version doesn't know."""
        while True:
            try:
                return fn(*args, **kw)
            except TypeError as e:
                bad = next((k for k in kw if k in str(e)), None) or (next(iter(kw)) if kw else None)
                if bad is None:
                    raise
                r.log(f"(pycolmap: dropping unsupported option {bad})")
                kw.pop(bad)

    t0 = time.time()
    mode = getattr(pycolmap.CameraMode, "SINGLE", None)
    call(pycolmap.extract_features, db, clean_dir, camera_mode=mode, camera_model=CAMERA_MODEL, device=dev)
    r.progress("poses", 0.3, f"features extracted · {time.time() - t0:.0f}s")
    r.log(f"features extracted in {time.time() - t0:.0f}s")

    t0 = time.time()
    if matching == "exhaustive" or n <= 120:
        call(pycolmap.match_exhaustive, db, device=dev)   # small sets: exhaustive is robust and fast on GPU
        how = "exhaustive"
    else:
        call(pycolmap.match_sequential, db, device=dev)
        how = "sequential"
    r.progress("poses", 0.6, f"{how} matching done · {time.time() - t0:.0f}s")
    r.log(f"{how} matching in {time.time() - t0:.0f}s")

    t0 = time.time()
    sparse = os.path.join(colmap_dir, "sparse")
    os.makedirs(sparse)
    recs = pycolmap.incremental_mapping(db, clean_dir, sparse)
    if not recs:
        raise PipelineError("COLMAP could not reconstruct camera poses. Capture more overlap/texture (see SOP)")
    best = max(recs, key=lambda k: recs[k].num_reg_images())
    r.log(f"mapping in {time.time() - t0:.0f}s · {len(recs)} model(s), largest has "
          f"{recs[best].num_reg_images()}/{n} images, {recs[best].num_points3D()} points")
    out = os.path.join(sparse, "0")
    if best != 0 or not os.path.isdir(out):
        tmp = os.path.join(colmap_dir, "best")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        recs[best].write(tmp)
        shutil.rmtree(sparse)
        os.makedirs(sparse)
        shutil.move(tmp, out)
    return recs[best].num_reg_images()


def _colmap_cli_sfm(clean_dir, processed_dir, matching, no_gpu, r):
    if __package__:
        from .activity import monitor_colmap
    else:
        from activity import monitor_colmap
    with monitor_colmap(processed_dir, r):
        return _colmap_cli_sfm_impl(clean_dir, processed_dir, matching, no_gpu, r)


def _colmap_cli_sfm_impl(clean_dir, processed_dir, matching, no_gpu, r):
    """SfM with the colmap CLI: SIFT + matching (GPU unless no_gpu), then the global mapper
    (COLMAP >= 3.12 / GLOMAP: robust on rotation-heavy phone video) with incremental mapping as fallback.

    Writes the largest model to <processed>/colmap/sparse/0.
    """
    photographic = matching == "sequential_transitive"
    if photographic:
        matching = "sequential"
    colmap_dir = os.path.join(processed_dir, "colmap")
    # COLMAP skips features and pairs already in its database. Keep them on a retry
    # of a long photographic job; interrupted mapping can safely be recomputed.
    if not photographic:
        shutil.rmtree(colmap_dir, ignore_errors=True)
    sparse = os.path.join(colmap_dir, "sparse")
    if photographic:
        shutil.rmtree(sparse, ignore_errors=True)
    os.makedirs(sparse)
    db = os.path.join(colmap_dir, "database.db")
    n = len(os.listdir(clean_dir))
    helptext = subprocess.run(["colmap", "help"], capture_output=True, text=True).stdout
    fe_help = subprocess.run(["colmap", "feature_extractor", "-h"], capture_output=True, text=True).stdout
    sect = ("FeatureExtraction", "FeatureMatching") if "FeatureExtraction.use_gpu" in fe_help else ("SiftExtraction", "SiftMatching")
    gpu = "0" if no_gpu else "1"
    keep = lambda line: None if re.search(r"error|warn|registered|Elapsed", line, re.I) else False  # noqa: E731

    _run(["colmap", "feature_extractor", "--database_path", db, "--image_path", clean_dir,
          "--ImageReader.single_camera", "1", "--ImageReader.camera_model", CAMERA_MODEL,
          f"--{sect[0]}.use_gpu", gpu], r, "poses", parse=keep)
    r.progress("poses", 0.3, "features extracted")
    if matching == "sequential" and n <= 150:
        matching = "exhaustive"  # small sets: every pair is cheap and keeps the walk in one model
    _run(["colmap", f"{matching}_matcher", "--database_path", db, f"--{sect[1]}.use_gpu", gpu],
         r, "poses", parse=keep)
    if photographic and matching == "sequential":
        _run(["colmap", "transitive_matcher", "--database_path", db, f"--{sect[1]}.use_gpu", gpu],
             r, "poses", parse=keep)
        r.log("sequential + transitive matching complete")
    r.progress("poses", 0.6, f"{matching} matching done")

    def registered(model):
        try:
            with open(os.path.join(model, "images.bin"), "rb") as fh:
                return struct.unpack("<Q", fh.read(8))[0]
        except OSError:
            return 0

    if "global_mapper" in helptext and not photographic:
        try:
            _run(["colmap", "global_mapper", "--database_path", db, "--image_path", clean_dir,
                  "--output_path", sparse], r, "poses", parse=keep)
        except PipelineError as e:
            r.log(f"global mapper failed ({str(e).splitlines()[0]}) — trying incremental mapping")
        best = max((registered(os.path.join(sparse, m)) for m in os.listdir(sparse)), default=0)
        if best >= 0.7 * n:
            r.log(f"global mapper registered {best}/{n} images")
            return
        if best:
            r.log(f"global mapper registered only {best}/{n} images — trying incremental mapping")
        shutil.rmtree(sparse)
        os.makedirs(sparse)
    r.progress("poses", 0.7, "incremental mapping")
    try:
        _run(["colmap", "mapper", "--database_path", db, "--image_path", clean_dir, "--output_path", sparse],
             r, "poses", parse=keep)
    except PipelineError:
        if not any(registered(os.path.join(sparse, m)) for m in os.listdir(sparse)):
            raise


def _keep_largest_model(processed_dir, r):
    """Make colmap/sparse/0 the model with the most registered images. Returns True if it changed."""
    import struct
    sparse = os.path.join(processed_dir, "colmap", "sparse")
    sizes = {}
    for m in os.listdir(sparse) if os.path.isdir(sparse) else []:
        f = os.path.join(sparse, m, "images.bin")
        if os.path.exists(f):
            with open(f, "rb") as fh:
                sizes[m] = struct.unpack("<Q", fh.read(8))[0]
    if not sizes:
        return False
    best = max(sizes, key=sizes.get)
    r.log(f"COLMAP models (images): {dict(sorted(sizes.items()))} → using model {best}")
    if best == "0":
        return False
    tmp = os.path.join(sparse, "_tmp")
    os.rename(os.path.join(sparse, "0"), tmp)
    os.rename(os.path.join(sparse, best), os.path.join(sparse, "0"))
    os.rename(tmp, os.path.join(sparse, best))
    return True


def clean_available():
    return vggt_available() and os.path.exists(GENV_SH)


def _genv(script, *args):
    """Run a gen/ script in the object-generation environment (TripoSG, SAM, ... live in their own venv)."""
    q = " ".join("'" + str(x).replace("'", "'\\''") + "'" for x in (os.path.join(GEN, script),) + args)
    return ["bash", "-c", f"source '{GENV_SH}' && exec python {q}"]


def _gen_parse(r, key):
    pat = re.compile(r"^step (\d+)/(\d+) \((\d+(?:\.\d+)?)%\)")

    def parse(line):
        m = pat.match(line)
        if m:
            return float(m.group(3)) / 100
        if line.startswith("["):
            return None
        return False if re.search(r"warn|Loading weights|it/s\]|final grids|sliced", line, re.I) else None
    return parse


def stage_understand(processed, work, r):
    out = os.path.join(work, "understand")
    if os.path.exists(os.path.join(out, "scene_graph.json")):
        return "skipped"
    if os.environ.get("PARALLAX_BUILDER") in ("scan", "polish"):          # the older single-frame understanding
        reuse = ["--reuse"] if os.path.exists(os.path.join(out, "detections.pkl")) else []
        _run(_genv("understand.py", "--processed", processed, "--out", out, "--preview-dir", os.path.join(work, "preview"),
                   *reuse), r, "understand", parse=_gen_parse(r, "understand"))
    else:   # the layout engineer: tracked identities, metric measurements, observed walls only
        reuse = ["--reuse"] if os.path.exists(os.path.join(out, "tracks.pkl")) else []
        _run(_genv("layout.py", "--processed", processed, "--out", out, "--preview-dir", os.path.join(work, "preview"),
                   *reuse), r, "understand", parse=_gen_parse(r, "understand"))
    g = json.load(open(os.path.join(out, "scene_graph.json")))
    walls = f", {len(g['room']['walls'])} observed walls" if "walls" in g["room"] else ""
    return f"{len(g['objects'])} objects{walls}, {g['room']['floor_area']} m² floor"


def build_kind(work):
    """world: every object measured from the video (default) · world+generated: the same, plus generated shapes for
    the objects flagged needs_mesh, after "Rebuild from layout" · generated: the old all-generated build (v1 plans, or
    PARALLAX_GENERATE_ALL=1 with a rebuild)."""
    g = json.load(open(os.path.join(work, "understand", "scene_graph.json")))
    if hybrid(work) and g.get("version") == 2 and not g.get("meshes"):
        return "world"         # twin: the splat is the view; objects are the measured plan (meshes only on Rebuild)
    # default (2026-10-15, the user's call): replicas: every object generated from its own video crop and fitted,
    # clean materials, the full room; ~40-60 min on the Thor. PARALLAX_BUILD=world: the ~9 min measured build.
    if g.get("version") != 2 or os.environ.get("PARALLAX_BUILD", "replica") != "world" or \
            (g.get("meshes") and os.environ.get("PARALLAX_GENERATE_ALL") == "1"):
        return "generated"
    if g.get("meshes") and any(o.get("needs_mesh") for o in g["objects"]):
        return "world+generated"
    return "world"


def wants_meshes(work):
    return build_kind(work) == "generated"


def stage_objects(processed, work, name, r):
    out = os.path.join(work, "composed")
    meshes = wants_meshes(work)
    if os.path.exists(os.path.join(out, "scene.json")) and (os.path.exists(os.path.join(out, "scene.glb")) or not meshes):
        return "skipped"
    if not meshes:   # the world: every object measured from the video and textured from it (gen/plan_scene.py)
        world = [] if hybrid(work) else ["--world", "--processed", processed]
        if build_kind(work) == "world+generated":
            # only the objects the video could not shape: generated and fitted, then textured from the video
            g = json.load(open(os.path.join(work, "understand", "scene_graph.json")))
            ids = [o["id"] for o in g["objects"] if o.get("needs_mesh")]
            gen_dir = os.path.join(work, "generated")
            _run(_genv("build_v2.py", "--processed", processed, "--understand", os.path.join(work, "understand"),
                       "--out", gen_dir, "--name", name, "--only", ",".join(ids), "--seeds", "1"),
                 r, "objects", parse=_gen_parse(r, "objects"))
            world += ["--generated", gen_dir]
        _run(_genv("plan_scene.py", "--understand", os.path.join(work, "understand"), "--out", out, "--name", name,
                   "--preview-dir", os.path.join(work, "preview"), *world),
             r, "objects", parse=_gen_parse(r, "objects"))
        m = json.load(open(os.path.join(out, "scene.json")))
        if hybrid(work):
            return f"{len(m['assets'])} objects measured from the video · splat view"
        fused = sum(str(x.get("method", "")).startswith("fused") for x in m["assets"])
        return (f"{len(m['assets'])} separate objects · {fused} shaped from the video, video textures · "
                f"{len(m.get('needs_mesh', []))} need a generated mesh")
    # polished build (gen/polish.py): clean product-shot references, TRELLIS.2 PBR assets, clean room. The older
    # photo-textured builder (build_scene.py) stays available via PARALLAX_BUILDER=scan
    g = json.load(open(os.path.join(work, "understand", "scene_graph.json")))
    if g.get("version") == 2:   # the full room first: walked outline, walls the video shows, a ceiling
        _run(_genv("plan_scene.py", "--understand", os.path.join(work, "understand"), "--out", out,
                   "--processed", processed, "--room-only"), r, "objects",
             parse=lambda line: None if line.startswith("[plan]") else False)
        g = json.load(open(os.path.join(work, "understand", "scene_graph.json")))
    script = "build_v2.py" if g.get("version") == 2 else \
        ("build_scene.py" if os.environ.get("PARALLAX_BUILDER") == "scan" else "polish.py")
    _run(_genv(script, "--processed", processed, "--understand", os.path.join(work, "understand"),
               "--out", out, "--name", name, "--preview-dir", os.path.join(work, "preview")),
         r, "objects", parse=_gen_parse(r, "objects"))
    m = json.load(open(os.path.join(out, "scene.json")))
    gen = sum("generated" in o["method"] for o in m["assets"])
    v = m.get("verification")
    if v:
        return f"{len(m['assets'])} objects · {v['verified']}/{v['objects']} verified against the video (agreement {v['mean_agreement']})"
    return f"{len(m['assets'])} objects ({gen} generated)"


def stage_physics(work, r):
    out = os.path.join(work, "composed")
    if hybrid(work) and not wants_meshes(work):
        return "skipped"            # splat view: plan_scene.py already wrote the measured colliders
    if os.path.exists(os.path.join(out, "physics.json")) and os.path.getmtime(os.path.join(out, "physics.json")) >= \
            os.path.getmtime(os.path.join(out, "scene.glb")):
        return "skipped"
    # world builds: objects are measured where they stand, so a short settle and a coarser decomposition suffice
    # furniture is a body you can push in every build (a world action model); world builds also skip the long settle
    lite = ["--movable-furniture"] if wants_meshes(work) else ["--seconds", "1.0", "--vhacd-resolution", "50000",
                                                               "--movable-furniture"]
    _run(_genv("physics.py", "--scene", out, *lite), r, "physics", parse=_gen_parse(r, "physics"))
    p = json.load(open(os.path.join(out, "physics.json")))
    return f"{sum(b['dynamic'] for b in p['bodies'])} movable, {sum(not b['dynamic'] for b in p['bodies'])} fixed"


def stage_publish(work, scene_dir, r):
    src = os.path.join(work, "composed")
    os.makedirs(scene_dir, exist_ok=True)
    for f in ("scene.glb", "scene.json", "nav.json", "pois.json", "physics.json", "floorplan.png"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(scene_dir, f))
    ply, graph = os.path.join(work, "splat.ply"), os.path.join(work, "understand", "scene_graph.json")
    if not (os.path.exists(ply) and os.path.exists(graph)):
        return "ready"
    # hybrid view layer: the splat in the plan's frame, listed in scene.json next to the meshes and colliders
    out = os.path.join(scene_dir, "scene.splat")
    phys = os.path.join(scene_dir, "physics.json")
    extra = ["--physics", phys] if os.path.exists(phys) and not os.path.exists(os.path.join(scene_dir, "scene.glb")) else []
    _run([sys.executable, os.path.join(SCRIPTS, "plan_splat.py"), "--ply", ply, "--graph", graph, "--out", out, *extra], r,
         "space", parse=lambda line: None if line.startswith("[plansplat]") else False)
    mf = os.path.join(scene_dir, "scene.json")
    if os.path.exists(mf):
        m = json.load(open(mf))
        m["splat"] = "scene.splat"
        json.dump(m, open(mf, "w"), indent=1)
    chk = json.load(open(out + ".check.json"))
    shaped = f", {chk['measured_colliders']} measured colliders" if "measured_colliders" in chk else ""
    return f"ready · splat in plan frame, floor y={chk['floor_y_m']} m, {chk['objects_filled']}/{chk['objects']} objects filled{shaped}"


def vggt_available():
    if os.environ.get("PARALLAX_POSES", "auto") == "colmap":
        return False
    try:
        import importlib.util
        import torch
        return importlib.util.find_spec("vggt") is not None and torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def stage_poses_vggt(clean_dir, processed_dir, r):
    """VGGT feed-forward poses + depth (robust on white walls, glossy floors, blur, compression)."""
    def parse(line):
        if line.startswith("[vggt]"):
            r.log(line)
            m = re.search(r"inference on|seed points|wrote", line)
            return {"inference on": 0.6, "seed points": 0.8, "wrote": 0.95}.get(m.group(0)) if m else None
        return False if "Warning" in line or "warn(" in line else None
    r.progress("poses", 0.05, "VGGT: predicting camera poses and depth")
    _run([sys.executable, os.path.join(SCRIPTS, "vggt_poses.py"), "--images", clean_dir, "--out", processed_dir,
          "--no-ba"], r, "poses", parse=parse)


def _poses_da3(clean_dir, processed_dir, r):
    """Depth Anything 3 cameras + depth: measured ~2-6x more self-consistent than VGGT on our walkthroughs, but ~4x
    slower on the Thor. DA3-GIANT-1.1 is CC BY-NC; DA3-LARGE-1.1 (Apache-2.0) via PARALLAX_DA3_MODEL."""
    tf = os.path.join(processed_dir, "transforms.json")
    model = os.environ.get("PARALLAX_DA3_MODEL", "depth-anything/DA3-GIANT-1.1")
    try:
        _run(_genv("da3_recon.py", "--images", clean_dir, "--out", processed_dir, "--model", model), r, "poses",
             parse=lambda line: None if line.startswith("[da3]") else (False if re.search(r"warn|Warn|WARN", line) else None))
        return f"{len(json.load(open(tf))['frames'])} cameras · {model.split('/')[-1]}"
    except PipelineError as e:
        r.log(f"DA3 failed ({str(e).splitlines()[0]}) — falling back to VGGT")
        shutil.rmtree(processed_dir, ignore_errors=True)
        return stage_poses(clean_dir, processed_dir, "sequential", False, r)


def stage_poses_metric(clean_dir, processed_dir, r):
    """Clean 3D: DA3 (or VGGT) cameras + depth, scaled to metres with
    MapAnything's metric depth — no guessed phone height. The layout engineer then checks the scale against
    standard object sizes (desk heights, doors)."""
    tf = os.path.join(processed_dir, "transforms.json")
    if os.path.exists(tf) and json.load(open(tf)).get("metric"):
        return "skipped"
    if ACCURATE:
        detail = _poses_da3(clean_dir, processed_dir, r)
    else:   # fast: VGGT (88 s on M7 vs 360 s for DA3-GIANT on M11, measured on the Thor)
        detail = stage_poses(clean_dir, processed_dir, "sequential", False, r)
    try:
        _run(_genv("metric_recon.py", "--images", clean_dir, "--out", processed_dir, "--scale", processed_dir,
                   "--max-frames", "40"), r, "poses",
             parse=lambda line: None if line.startswith("[metric]") else (False if re.search(r"warn|Warn", line) else None))
        m = json.load(open(tf))
        return f"{detail} · metric x{m.get('metric_scale', 1):.3f} (MapAnything)"
    except PipelineError as e:
        # not silent: the plan, scene.json and the viewer all say the sizes are a guess (gen/layout.py reads this)
        r.log(f"⚠ metric scaling failed ({str(e).splitlines()[0]}) — sizes are GUESSED from an assumed phone height")
        open(os.path.join(processed_dir, "SCALE_GUESSED"), "w").write(str(e)[:2000])
        return f"{detail} · ⚠ scale guessed (MapAnything failed)"


def photo_coverage(clean_dir, processed_dir, minimum=.85):
    with open(os.path.join(processed_dir, "transforms.json")) as f:
        registered = len(json.load(f)["frames"])
    total = sum(os.path.splitext(f)[1].lower() in IMAGE_EXT for f in os.listdir(clean_dir))
    if total and registered < total * minimum:
        raise PipelineError(f"Only {registered}/{total} photographic cameras reconstructed. "
                            "Refusing to train a partial scene; recover overlapping COLMAP fragments first.")
    model = os.path.join(processed_dir, "colmap", "sparse", "0")
    if os.path.isfile(os.path.join(model, "images.bin")):
        from pathlib import Path
        from scripts.recover_colmap import trajectory_stats
        try:
            trajectory_stats(Path(model))
        except RuntimeError as error:
            raise PipelineError(str(error)) from error
    return registered, total


def stage_pose_recovery(clean_dir, processed_dir, source, r):
    try:
        from .activity import monitor_colmap
    except ImportError:
        from activity import monitor_colmap
    if os.path.exists(os.path.join(processed_dir, "transforms.json")):
        photo_coverage(clean_dir, processed_dir, .9)
        return "skipped"
    colmap = os.path.join(processed_dir, "colmap")
    os.makedirs(colmap, exist_ok=True)
    database = os.path.join(colmap, "database.db")
    if not os.path.exists(database):
        shutil.copy2(os.path.join(source, "colmap", "database.db"), database)
    total = sum(os.path.splitext(f)[1].lower() in IMAGE_EXT for f in os.listdir(clean_dir))

    def activity(line):
        if line.startswith("[recover]"):
            r.progress("poses", 0, line)
        return None

    with monitor_colmap(processed_dir, r):
        _run([sys.executable, os.path.join(SCRIPTS, "recover_colmap.py"),
              "--source", os.path.join(source, "colmap", "sparse"),
              "--out", os.path.join(colmap, "sparse", "0"),
              "--work", os.path.join(colmap, "recovery"), "--expected", total,
              "--database", database, "--images", clean_dir], r, "poses", parse=activity)
    r.progress("poses", .9, "Converting recovered cameras at full image resolution")
    _run(["ns-process-data", "images", "--data", clean_dir, "--output-dir", processed_dir,
          "--skip-colmap", "--colmap-model-path", "colmap/sparse/0"], r, "poses")
    registered, total = photo_coverage(clean_dir, processed_dir, .9)
    return f"{registered}/{total} cameras · recovered fragments + global bundle adjustment"


def stage_poses(clean_dir, processed_dir, matching, no_gpu, r):
    tf = os.path.join(processed_dir, "transforms.json")
    if os.path.exists(tf):
        if matching == "sequential_transitive":
            photo_coverage(clean_dir, processed_dir)
        return "skipped"
    if matching != "sequential_transitive" and vggt_available():
        try:
            stage_poses_vggt(clean_dir, processed_dir, r)
            n = len(os.listdir(clean_dir))
            with open(tf) as f:
                used = len(json.load(f)["frames"])
            try:
                _preview(os.path.dirname(processed_dir), "poses.jpg", _poses_preview(processed_dir))
            except Exception as e:  # noqa: BLE001
                r.log(f"(no pose preview: {e})")
            return f"{used}/{n} cameras · VGGT"
        except PipelineError as e:
            r.log(f"VGGT failed ({str(e).splitlines()[0]}) — falling back to COLMAP")
            shutil.rmtree(processed_dir, ignore_errors=True)
    # 1st choice: pycolmap-cuda12 (GPU SIFT) → nerfstudio converts the model to transforms.json
    used_gpu = False
    try:
        _pycolmap_sfm(clean_dir, processed_dir, matching, r)
        r.progress("poses", 0.9, "converting to nerfstudio format")
        _run(["ns-process-data", "images", "--data", clean_dir, "--output-dir", processed_dir,
              "--skip-colmap", "--colmap-model-path", "colmap/sparse/0"], r, "poses")
        used_gpu = True
    except PipelineError:
        raise
    except Exception as e:  # noqa: BLE001 — anything wrong with pycolmap: use the colmap CLI instead
        r.log(f"GPU COLMAP unavailable ({str(e)[:160]}) — falling back to the colmap CLI")
        shutil.rmtree(processed_dir, ignore_errors=True)

    if not used_gpu:
        _colmap_cli_sfm(clean_dir, processed_dir, matching, no_gpu, r)
        _keep_largest_model(processed_dir, r)
        if not os.path.exists(os.path.join(processed_dir, "colmap", "sparse", "0", "images.bin")):
            raise PipelineError("COLMAP could not reconstruct camera poses. Walk through the space instead of "
                                "turning on the spot, with more light/texture (see SOP)")
        r.progress("poses", 0.9, "converting to nerfstudio format")
        _run(["ns-process-data", "images", "--data", clean_dir, "--output-dir", processed_dir,
              "--skip-colmap", "--colmap-model-path", "colmap/sparse/0"], r, "poses")
    if not os.path.exists(tf):
        raise PipelineError("COLMAP could not reconstruct camera poses. Capture more overlap/texture (see SOP)")
    with open(tf) as f:
        registered = len(json.load(f)["frames"])
    total = len(os.listdir(clean_dir))
    r.log(f"COLMAP registered {registered}/{total} images ({'GPU' if used_gpu or not no_gpu else 'CPU'})")
    try:
        _preview(os.path.dirname(processed_dir), "poses.jpg", _poses_preview(processed_dir))
    except Exception as e:  # noqa: BLE001
        r.log(f"(no pose preview: {e})")
    if registered < 0.5 * total:
        r.log("⚠️  fewer than half the images registered — parts of the space may be missing")
    if matching == "sequential_transitive":
        photo_coverage(clean_dir, processed_dir)
    return f"{registered}/{total} cameras · {'GPU' if used_gpu or not no_gpu else 'CPU'}"


def stage_train(processed_dir, train_dir, preset, r):
    p = PRESETS[preset]
    trainer = p.get("trainer", os.environ.get("PARALLAX_TRAINER", "gsplat"))
    if trainer not in ("splatfacto", "splatfacto-big"):
        return stage_train_gsplat(processed_dir, train_dir, preset, r)
    cfg = _latest_config(train_dir)
    resume = []
    if cfg:
        checkpoints = [(int(m.group(1)), os.path.join(d, f)) for d, _, fs in os.walk(os.path.dirname(cfg))
                       for f in fs if (m := re.fullmatch(r"step-(\d+)\.ckpt", f))]
        if checkpoints:
            step, checkpoint = max(checkpoints)
            with open(cfg) as f:
                saved_config = f.read()
                budget = re.search(r"^max_num_iterations:\s*(\d+)", saved_config, re.M)
            expected = int(budget.group(1)) if budget else p["iters"]
            if step >= expected - 1:
                return "skipped"
            resume = ["--load-dir", os.path.dirname(checkpoint), "--load-step", str(step)]
            r.log(f"resuming training from checkpoint step {step}")
            r.progress("train", step / p["iters"], f"Restoring checkpoint step {step:,}/{p['iters']:,}")
    pat = re.compile(r"^\s*(\d+)\s+\((\d+(?:\.\d+)?)%\)")

    def parse(line):
        m = pat.match(line)
        if m:
            # Native percentages use the remaining budget after resume.
            return min(int(m.group(1)) / p["iters"], 0.9999)
        if line.startswith("Step (% Done)") or not line.strip("- "):
            return False
        return None

    if p.get("photo"):
        with open(os.path.join(processed_dir, "transforms.json")) as f:
            poses = np.asarray([fr["transform_matrix"] for fr in json.load(f)["frames"]])
        radii = np.linalg.norm(poses[:, :3, 3] - poses[:, :3, 3].mean(0), axis=1)
        # Nerfstudio scales by the furthest camera. A few distant/bad poses can
        # shrink a close-up object behind its fixed 0.01 near plane. Compensate
        # using the central trajectory; the saved dataparser transform records it.
        factor = float(np.clip(radii.max() / max(np.percentile(radii, 90), 1e-8), 1, 100))
        if resume:
            # A checkpoint's means are in its saved normalization frame. Retrying
            # older runs must not move their cameras into the new normalization.
            saved_factor = re.search(r"^\s+scale_factor:\s*([0-9.eE+-]+)\s*$", saved_config, re.M)
            factor = float(saved_factor.group(1)) if saved_factor else 1.0
        # Auto downscaling otherwise turns 3840 px images into 960 px when the
        # ns-process-data pyramid is present, silently losing the requested detail.
        r.log(f"photographic pose normalization: x{factor:.3f} (furthest / 90th-percentile camera radius)")
        cmd = [sys.executable, os.path.join(SCRIPTS, "train_photo.py"), "--data", processed_dir,
               "--out", train_dir, "--iters", p["iters"], "--cap", p["gs_cap"],
               "--densify", p["densify"], "--stop-split", p["stop_split"], "--cull-scale", p["cull_scale"],
               "--scale-factor", factor, "--downscale-factor", str(p.get("train_downscale", 1)), *resume]
        if "resolution_downscales" in p:
            cmd.extend(("--resolution-downscales", str(p["resolution_downscales"])))
        if p.get("rasterize_mode"):
            cmd.extend(("--rasterize-mode", p["rasterize_mode"]))
        _run(cmd, r, "train", parse=parse, stall_timeout=900,
             env={"MAX_JOBS": os.environ.get("MAX_JOBS", "2"),
                  "PYTHONPATH": ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")})
        return f"{p['iters']} iterations · capped {trainer} · ≤{p['gs_cap']:,} Gaussians"
    _run(["ns-train", trainer, "--data", processed_dir, "--output-dir", train_dir,
          "--pipeline.model.densify-grad-thresh", p["densify"],
          "--pipeline.model.stop-split-at", p["stop_split"],
          "--pipeline.model.cull-scale-thresh", p["cull_scale"],
          "--max-num-iterations", p["iters"], "--steps-per-save", 2000,
          "--viewer.quit-on-train-completion", "True", "--vis", "tensorboard", *resume], r, "train", parse=parse,
         env={"MAX_JOBS": os.environ.get("MAX_JOBS", "2")})  # gsplat's first-run CUDA compile OOMs Colab with more jobs
    return f"{p['iters']} iterations · {trainer}"


def stage_train_gsplat(processed_dir, train_dir, preset, r):
    """Geometry-aware 3DGS (scripts/train_splat.py): depth priors, MCMC, flat splats, pose + exposure refinement."""
    work = os.path.dirname(train_dir)
    ply = os.path.join(work, "splat.ply")
    if os.path.exists(ply):
        return "skipped"
    p = PRESETS[preset]
    pat = re.compile(r"^step (\d+)/(\d+) \((\d+(?:\.\d+)?)%\)")

    def parse(line):
        m = pat.match(line)
        if m:
            return float(m.group(3)) / 100
        return None if line.startswith("[train]") or "Error" in line else False

    _run([sys.executable, os.path.join(SCRIPTS, "train_splat.py"), "--data", processed_dir, "--out", ply,
          "--iters", p["gs_iters"], "--cap", p["gs_cap"], "--max-side", p.get("gs_side", p["max_side"]),
          "--init", p.get("gs_init", "sparse"), "--refine-every", p.get("gs_refine_every", 100),
          "--preview-dir", os.path.join(work, "preview")], r, "train", parse=parse)
    return f"{p['gs_iters']} iterations · {p.get('gs_init', 'sparse')} start · geometry-aware"


def _latest_config(train_dir):
    found = [os.path.join(d, f) for d, _, fs in os.walk(train_dir) for f in fs if f == "config.yml"] if os.path.isdir(train_dir) else []
    # A failed startup may save a newer config without ever saving weights.
    # Keep resuming/exporting the most recent attempt that actually has a checkpoint.
    for cfg in sorted(found, reverse=True):
        if any(f.endswith(".ckpt") for _, _, files in os.walk(os.path.dirname(cfg)) for f in files):
            return cfg
    return sorted(found)[-1] if found else None


def stage_export(train_dir, work, r):
    ply = os.path.join(work, "splat.ply")
    if os.path.exists(ply):
        return "skipped"
    cfg = _latest_config(train_dir)
    if not cfg:
        raise PipelineError("No trained model found")
    # Resume metadata points at the input checkpoint, which may already have
    # been rotated away. Evaluation must use this run's latest saved weights.
    with open(cfg) as f:
        export_config = re.sub(r"^load_step:.*$", "load_step: null", f.read(), flags=re.M)
    cfg = os.path.join(os.path.dirname(cfg), "config-export.yml")
    with open(cfg, "w") as f:
        f.write(export_config)
    _run(["ns-export", "gaussian-splat", "--load-config", cfg, "--output-dir", work], r, "export",
         env={"PYTHONPATH": ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")})
    return f"{os.path.getsize(ply) / 1e6:.0f} MB"


def stage_space(ply, processed_dir, train_dir, out_dir, name, capture_height, extra, r):
    cmd = [sys.executable, os.path.join(SCRIPTS, "build_space.py"), "--splat", ply, "--out", out_dir,
           "--name", name, "--capture-height", capture_height]
    if processed_dir and os.path.exists(os.path.join(processed_dir, "transforms.json")):
        cmd += ["--processed", processed_dir, "--training-dir", train_dir]
    cmd += extra
    steps = {"[1/6]": 0.05, "[2/6]": 0.2, "[3/6]": 0.35, "[4/6]": 0.45, "[5/6]": 0.7, "[6/6]": 0.9}

    def parse(line):
        for k, v in steps.items():
            if line.startswith(k):
                r.log(line)
                return v
        return None

    audit = (processed_dir and train_dir and os.path.exists(os.path.join(processed_dir, "transforms.json")))
    audit_cmd = [sys.executable, os.path.join(SCRIPTS, "audit_export.py"), "--ply", ply,
                 "--data", processed_dir or "", "--training-dir", train_dir or "", "--scene", out_dir]
    # Save the previous export's measured degradation before replacing it.
    before = os.path.join(os.path.dirname(ply), "quality-before")
    if audit and os.path.exists(os.path.join(out_dir, "scene.json")) and not os.path.exists(os.path.join(before, "quality.json")):
        _run(audit_cmd + ["--out", before], r, "space")
    _run(cmd, r, "space", parse=parse,
         env={"PYTHONPATH": ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")})
    if audit and "--photo" in extra:
        preview = os.path.join(os.path.dirname(ply), "preview")
        _run(audit_cmd + ["--out", preview], r, "space")
        shutil.copyfile(os.path.join(preview, "quality.json"), os.path.join(out_dir, "quality.json"))
    return "ready"


# ── orchestration ─────────────────────────────────────────────────────────────

def run(input_path, scene_dir, work_dir, name, preset="fast", capture_height=1.4, fps=None,
        matching="sequential", no_gpu_colmap=None, scale=None, up=None, reporter=None, review=False, pose_recovery=None):
    """Run the pipeline for one space. scene_dir receives the web scene."""
    r = reporter or ConsoleReporter()
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(scene_dir, exist_ok=True)
    kind = input_kind(input_path)
    extra = []
    if scale:
        extra += ["--scale", str(scale)]
    if up:
        extra += ["--up", *[str(v) for v in up]]
    if no_gpu_colmap is None:
        no_gpu_colmap = os.environ.get("COLMAP_NO_GPU") == "1"

    if kind == "scene_zip":
        with zipfile.ZipFile(input_path) as z:
            z.extractall(scene_dir)
        # tolerate zips with a top-level folder
        if not os.path.exists(os.path.join(scene_dir, "scene.json")):
            for d in os.listdir(scene_dir):
                inner = os.path.join(scene_dir, d)
                if os.path.exists(os.path.join(inner, "scene.json")):
                    for f in os.listdir(inner):
                        shutil.move(os.path.join(inner, f), scene_dir)
                    os.rmdir(inner)
        for key, _ in STAGES:
            r.stage(key, "skipped", "imported")
        return

    if kind == "ply":
        for key, _ in STAGES[:-1]:
            r.stage(key, "skipped", "splat provided")
        r.stage("space", "running")
        if PRESETS[preset].get("photo"):
            extra.append("--photo")
        detail = stage_space(input_path, None, None, scene_dir, name, capture_height, extra, r)
        r.stage("space", "done", detail)
        return

    caps = capabilities()
    if not caps["canReconstruct"]:
        missing = [t for t, ok in caps["tools"].items() if not ok]
        raise PipelineError("This machine cannot reconstruct from photos/video (missing: " + ", ".join(missing)
                            + "). Use the Colab GPU worker, or upload a .ply splat.")

    p = PRESETS[preset]
    if p.get("photo"):
        extra.append("--photo")
        if p.get("rasterize_mode"):
            extra.extend(("--rasterize-mode", p["rasterize_mode"]))
        if p.get("walk_proxy"):
            extra.append("--walk-proxy")
    frames = os.path.join(work_dir, "frames")
    clean_dir = os.path.join(work_dir, "frames_clean")
    processed = os.path.join(work_dir, "processed")
    train = os.path.join(work_dir, "training")
    ply = os.path.join(work_dir, "splat.ply")

    def step(key, fn, *args):
        r.stage(key, "running")
        t0 = time.time()
        detail = fn(*args)
        r.stage(key, "done", f"{detail} · {time.time() - t0:.0f}s" if detail != "skipped" else "skipped")

    use_vggt = vggt_available()
    clean = preset in ("clean", "twin")
    if not clean:
        # Establish this preset's stage denominator before any work starts.
        for key in CLEAN_STAGES:
            r.stage(key, "skipped", "splat preset")
    if preset == "twin":
        os.makedirs(work_dir, exist_ok=True)
        open(os.path.join(work_dir, "twin"), "w").close()
    if clean and not clean_available():
        raise PipelineError("The clean 3D pipeline needs VGGT and the generation environment (~/parallax/genv.sh)")
    if kind == "video":
        # VGGT keeps frames COLMAP would drop, so sample denser and let the sharpness pass pick the best
        step("frames", stage_frames, input_path, frames,
             fps or (p["fps"] if use_vggt or p.get("photo") else 2.0), r)
    else:
        if kind == "images_zip" and not (os.path.isdir(frames) and os.listdir(frames)):
            os.makedirs(frames, exist_ok=True)
            with zipfile.ZipFile(input_path) as z:
                for i, n in enumerate(sorted(n for n in z.namelist() if os.path.splitext(n)[1].lower() in IMAGE_EXT)):
                    with z.open(n) as src, open(os.path.join(frames, f"frame_{i:05d}{os.path.splitext(n)[1].lower()}"), "wb") as dst:
                        shutil.copyfileobj(src, dst)
        elif kind == "images":
            frames = input_path
        r.stage("frames", "done", f"{len(os.listdir(frames))} photos")
    step("sharpness", stage_sharpness, frames, clean_dir, p["vggt_frames"] if use_vggt and clean else p["max_frames"], 8.0, r,
         p["max_side"])
    if pose_recovery:
        if not p.get("photo"):
            raise PipelineError("Fragment recovery requires a photographic preset")
        step("poses", stage_pose_recovery, clean_dir, processed, pose_recovery, r)
    elif clean:
        step("poses", stage_poses_metric, clean_dir, processed, r)
    else:
        step("poses", stage_poses, clean_dir, processed,
             "sequential_transitive" if p.get("photo") else matching, no_gpu_colmap, r)
    if clean:
        # hybrid: the photo splat you see, trained on the same metric cameras the plan uses (docs/fast-build-plan.md)
        splat_job = None
        if hybrid(work_dir):
            # trained alongside the layout: SAM 3 leaves the GPU idle during its per-frame CPU work, so the two
            # overlap instead of adding up. Joined before anything reads splat.ply.
            splat_err = []

            def train_splat():
                try:
                    step("train", stage_train_gsplat, processed, train, preset, r)
                except BaseException as e:  # noqa: BLE001 — re-raised on the pipeline thread
                    splat_err.append(e)
            splat_job = threading.Thread(target=train_splat, name="splat-train", daemon=True)
            splat_job.start()
            r.stage("export", "skipped", "hybrid: placed in the plan frame when published")
        else:
            for key in SPLAT_STAGES:
                r.stage(key, "skipped", "clean 3D: no splats")

        def join_splat():
            if splat_job:
                splat_job.join()
                if splat_err:
                    raise splat_err[0]
        step("understand", stage_understand, processed, work_dir, r)
        if review:
            g = json.load(open(os.path.join(work_dir, "understand", "scene_graph.json")))
            if not g.get("approved") and not os.path.exists(os.path.join(work_dir, "composed", "scene.glb")):
                raise ReviewNeeded()
        step("objects", stage_objects, processed, work_dir, name, r)
        step("physics", stage_physics, work_dir, r)
        join_splat()
        step("space", stage_publish, work_dir, scene_dir, r)
        return
    step("train", stage_train, processed, train, preset, r)
    step("export", stage_export, train, work_dir, r)
    step("space", stage_space, ply, processed, train, scene_dir, name, capture_height, extra, r)


def main():
    ap = argparse.ArgumentParser(description="Parallax pipeline (CLI)")
    ap.add_argument("input", help="video file, folder/zip of photos, .ply splat, or scene zip")
    ap.add_argument("--scene", required=True, help="scene id (folder name)")
    ap.add_argument("--name", help="display name")
    ap.add_argument("--preset", choices=PRESETS, default="fast")
    ap.add_argument("--capture-height", type=float, default=1.4)
    ap.add_argument("--fps", type=float, default=None, help="frames per second to sample (default: from the preset)")
    ap.add_argument("--matching", default="sequential", choices=["sequential", "exhaustive", "vocab_tree"])
    ap.add_argument("--scale", type=float)
    ap.add_argument("--up", type=float, nargs=3)
    ap.add_argument("--spaces-dir", default=os.environ.get("NAMMA_SPACES_DIR", os.path.join(ROOT, "spaces")))
    ap.add_argument("--work-dir", default=os.environ.get("NAMMA_WORK_DIR", os.path.join(ROOT, "data")))
    a = ap.parse_args()
    t0 = time.time()
    try:
        sdir = os.path.join(a.spaces_dir, a.scene)
        os.makedirs(sdir, exist_ok=True)
        meta = os.path.join(sdir, "meta.json")
        if not os.path.exists(meta):
            with open(meta, "w") as f:
                json.dump({"name": a.name or a.scene, "preset": a.preset, "created": time.time(),
                           "captureHeight": a.capture_height}, f)
        run(a.input, os.path.join(sdir, "scene"), os.path.join(a.work_dir, a.scene), a.name or a.scene,
            a.preset, a.capture_height, a.fps, a.matching, scale=a.scale, up=a.up)
    except PipelineError as e:
        print(f"\n❌ {e}")
        sys.exit(1)
    print(f"\n✅ Done in {(time.time() - t0) / 60:.1f} min → open http://localhost:8000/spaces/{a.scene}")


if __name__ == "__main__":
    main()
