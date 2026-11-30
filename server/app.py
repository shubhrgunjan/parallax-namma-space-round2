"""
app.py — Parallax backend.

Serves the web app, accepts captures, runs the reconstruction pipeline as background
jobs and stores the resulting spaces.

    uvicorn server.app:app --port 8000          (or ./start.sh)

Where the heavy lifting happens
-------------------------------
* On a machine with an NVIDIA GPU + nerfstudio (e.g. Colab), jobs run locally.
* Anywhere else (e.g. a MacBook), video/photo jobs are forwarded to a *GPU worker*:
  another copy of this same server running on Colab, reachable through a tunnel.
  The finished scene is downloaded back, so the space lives on this machine.
  .ply splats and scene zips never need a GPU and are always processed locally.

Environment
-----------
NAMMA_SPACES_DIR   where spaces are stored            (default <repo>/spaces)
NAMMA_WORK_DIR     pipeline scratch (frames, COLMAP…)  (default <repo>/data)
NAMMA_TOKEN        if set, required for every write (header X-Namma-Token)
"""

import collections
import io
import json
import os
import queue
import re
import secrets
import shutil
import threading
import time
import traceback
import zipfile

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import layout_api, pipeline, render

ROOT = pipeline.ROOT
SPACES = os.environ.get("NAMMA_SPACES_DIR", os.path.join(ROOT, "spaces"))
WORK = os.environ.get("NAMMA_WORK_DIR", os.path.join(ROOT, "data"))
SAMPLES = os.path.join(ROOT, "samples")
DIST = os.path.join(ROOT, "web", "dist")
TOKEN = os.environ.get("NAMMA_TOKEN") or None
SETTINGS_FILE = os.path.join(SPACES, "settings.json")
INSTANCE = secrets.token_hex(8)  # lets a server notice its GPU worker URL points back at itself
os.makedirs(SPACES, exist_ok=True)

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SCENE_FILES = {"scene.json", "scene.splat", "scene.ply", "quality.json", "nav.json", "pois.json", "nav_preview.png", "floorplan.png",
               "scene.glb", "physics.json", "edits.json"}

app = FastAPI(title="Parallax")
# the public site (Vercel) calls this server across origins through the Tailscale Funnel (thor/parallax funnel);
# writes still need the token, so CORS only lets these pages ask
CORS_ORIGINS = [o.strip() for o in os.environ.get(
    "PARALLAX_CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"],
                   allow_headers=["X-Namma-Token", "Content-Type"], max_age=3600)


# ── helpers ───────────────────────────────────────────────────────────────────

def require_token(request: Request):
    if TOKEN and request.headers.get("x-namma-token") != TOKEN and request.query_params.get("token") != TOKEN:
        raise HTTPException(401, "This server needs an access token — open the link with ?token=… (run: parallax url)")


def check_id(sid):
    if not ID_RE.match(sid):
        raise HTTPException(400, "bad id")
    return sid


def space_dir(sid):
    return os.path.join(SPACES, check_id(sid))


def scene_dir(sid):
    """Directory with the web scene files (samples are read-only)."""
    d = os.path.join(SPACES, check_id(sid), "scene")
    if os.path.isdir(d):
        return d
    s = os.path.join(SAMPLES, sid)
    return s if os.path.isdir(s) else d


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, data):
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"   # writers on two threads must not share a temp file
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def settings():
    return read_json(SETTINGS_FILE, {}) or {}


# ── jobs ──────────────────────────────────────────────────────────────────────

class Job(pipeline.ConsoleReporter):
    """Pipeline state for one space, mirrored to <space>/job.json."""

    def __init__(self, sid, data=None):
        self.sid = sid
        self.lock = threading.Lock()
        d = data or {}
        self.state = d.get("state", "draft")          # draft · queued · running · done · failed
        self.error = d.get("error")
        self.stages = d.get("stages") or {k: {"state": "pending", "detail": "", "progress": 0} for k, _ in pipeline.STAGES}
        self.log_lines = collections.deque(d.get("log", []), maxlen=400)
        self.log_count = d.get("logCount", len(self.log_lines))
        self.started = d.get("started")
        self.finished = d.get("finished")
        self.where = d.get("where", "")
        self._saved = 0.0
        self.proc = None               # running subprocess (local jobs)
        self.cancel_requested = False

    def cancel(self):
        """Stop the job: kill the running tool (whole process group) or stop polling the worker."""
        self.cancel_requested = True
        for proc in list(getattr(self, "procs", None) or []) + ([self.proc] if self.proc else []):
            pipeline.cancel_process(proc)

    def to_dict(self, log_tail=400):
        with self.lock:
            return {"state": self.state, "error": self.error, "stages": self.stages, "where": self.where,
                    "started": self.started, "finished": self.finished,
                    "log": list(self.log_lines)[-log_tail:], "logCount": self.log_count}

    def save(self, force=False):
        now = time.time()
        if force or now - self._saved > 1.0:
            self._saved = now
            if os.path.isdir(space_dir(self.sid)):  # may have been deleted while running
                write_json(os.path.join(space_dir(self.sid), "job.json"), self.to_dict())

    # reporter interface used by pipeline.run
    def stage(self, key, state, detail=""):
        with self.lock:
            st = self.stages.setdefault(key, {})
            st.update(state=state, detail=detail, progress=1 if state in ("done", "skipped") else st.get("progress", 0))
            if state == "running":
                st["progress"] = 0
                st["started"] = time.time()
                st["lastActivityAt"] = st["started"]
            if state in ("done", "skipped"):
                st["ended"] = time.time()
        self.log(f"▸ {dict(pipeline.STAGES).get(key, key)}: {state} {detail}".rstrip())
        self.save(force=True)

    def progress(self, key, frac, detail=""):
        with self.lock:
            st = self.stages.setdefault(key, {})
            st["progress"] = round(frac, 4)
            st["lastActivityAt"] = time.time()
            if detail:
                st["detail"] = detail
        self.save()

    def log(self, line):
        with self.lock:
            self.log_lines.append(line)
            self.log_count += 1
            for st in self.stages.values():
                if st.get("state") == "running":
                    st["lastActivityAt"] = time.time()
        self.save()

    def reset(self):
        with self.lock:
            self.error = None
            self.finished = None
            for st in self.stages.values():
                if st.get("state") != "done":
                    st.update(state="pending", progress=0, detail="")


JOBS = {}
QUEUE = queue.Queue()


def get_job(sid):
    if sid not in JOBS:
        JOBS[sid] = Job(sid, read_json(os.path.join(space_dir(sid), "job.json")))
    return JOBS[sid]


def find_upload(sid):
    up = os.path.join(space_dir(sid), "upload")
    files = [f for f in os.listdir(up) if not f.endswith(".part")] if os.path.isdir(up) else []
    return os.path.join(up, files[0]) if files else None


def worker_loop():
    while True:
        sid = QUEUE.get()
        job = get_job(sid)
        if job.state != "queued" or not os.path.isdir(space_dir(sid)):
            continue  # cancelled or deleted while waiting
        meta = read_json(os.path.join(space_dir(sid), "meta.json"), {})
        job.cancel_requested = False
        job.state, job.started = "running", time.time()
        job.save(force=True)
        try:
            src = find_upload(sid)
            if not src:
                raise pipeline.PipelineError("No capture uploaded")
            kind = pipeline.input_kind(src)
            needs_gpu = kind in ("video", "images_zip")
            worker = settings().get("gpuWorkerUrl")
            caps = pipeline.capabilities()
            if needs_gpu and not caps["canReconstruct"]:
                if not worker:
                    missing = ", ".join(t for t, ok in caps["tools"].items() if not ok)
                    raise pipeline.PipelineError(
                        f"This machine cannot reconstruct (missing: {missing}). On a GPU machine re-run the setup; "
                        "otherwise start the Colab GPU worker and paste its URL in Settings, or upload a .ply splat.")
                job.where = "GPU worker"
                run_remote(job, sid, src, meta)
            else:
                job.where = "this machine"
                pipeline.run(src, os.path.join(space_dir(sid), "scene"), os.path.join(WORK, sid),
                             meta.get("name", sid), meta.get("preset", "fast"), meta.get("captureHeight", 1.4),
                             scale=meta.get("scale"), up=meta.get("up"), reporter=job, review=meta.get("review", False),
                             pose_recovery=os.path.join(WORK, meta["poseRecoveryFrom"], "processed") if meta.get("poseRecoveryFrom") else None)
            job.state = "done"
        except pipeline.ReviewNeeded:
            job.state, job.error = "review", None
            job.log("⏸ Layout ready — review and edit it, then press “Approve & build”")
            job.stages.setdefault("objects", {}).update(state="pending", detail="waiting for your layout review", progress=0)
        except pipeline.Cancelled:
            job.state, job.error = "cancelled", "Cancelled — press Retry to run it again"
            job.log("■ Cancelled")
            for st in job.stages.values():
                if st.get("state") == "running":
                    st["state"] = "pending"
        except Exception as e:  # noqa: BLE001 — surface every failure to the UI
            job.state = "failed"
            job.error = str(e) if isinstance(e, pipeline.PipelineError) else f"{type(e).__name__}: {e}"
            job.log(traceback.format_exc() if not isinstance(e, pipeline.PipelineError) else f"❌ {e}")
            for st in job.stages.values():
                if st.get("state") == "running":
                    st["state"] = "failed"
        job.finished = time.time()
        job.save(force=True)


# ── remote GPU worker (another instance of this server, e.g. on Colab) ────────

def run_remote(job, sid, src, meta):
    import requests

    s = settings()
    base = s["gpuWorkerUrl"].rstrip("/")
    hdr = {"X-Namma-Token": s.get("gpuWorkerToken", "")}
    if requests.get(f"{base}/api/health", timeout=15).json().get("instance") == INSTANCE:
        raise pipeline.PipelineError("The GPU worker URL in Settings points at this server, which is missing its GPU "
                                     "tools. Clear it in Settings and re-run the setup.")
    job.log(f"Forwarding to GPU worker {base}")
    r = requests.post(f"{base}/api/spaces", json={k: meta.get(k) for k in ("name", "preset", "captureHeight", "scale", "up")},
                      headers=hdr, timeout=30)
    if r.status_code == 401:
        raise pipeline.PipelineError("GPU worker refused the token — paste the token printed by the Colab notebook in Settings")
    r.raise_for_status()
    rid = r.json()["id"]

    size = os.path.getsize(src)
    job.stage("frames", "running", "sending capture to GPU worker")

    class Progress(io.RawIOBase):
        """File wrapper with a known length, so requests streams it (no chunked encoding)."""

        def __init__(self, f):
            self.f, self.sent = f, 0

        def __len__(self):
            return size

        def read(self, n=-1):
            b = self.f.read(n if n and n > 0 else 1 << 20)
            self.sent += len(b)
            job.progress("frames", self.sent / size * 0.99,
                         f"uploading to GPU worker {self.sent / 1e6:.0f}/{size / 1e6:.0f} MB")
            return b

    with open(src, "rb") as f:
        r = requests.put(f"{base}/api/spaces/{rid}/upload", params={"filename": os.path.basename(src)},
                         data=Progress(f), headers=hdr, timeout=3600)
    if not r.ok:
        raise pipeline.PipelineError(f"GPU worker rejected the upload: {r.status_code} {r.text[:200]}")
    requests.post(f"{base}/api/spaces/{rid}/start", headers=hdr, timeout=30).raise_for_status()

    seen = 0
    last_ok = time.time()
    while True:
        time.sleep(3)
        if job.cancel_requested:
            try:
                requests.post(f"{base}/api/spaces/{rid}/cancel", headers=hdr, timeout=15)
            except Exception:  # noqa: BLE001 — best effort; the worker may already be gone
                pass
            raise pipeline.Cancelled("Cancelled")
        if (settings().get("gpuWorkerUrl") or "").rstrip("/") != base:
            raise pipeline.PipelineError("The GPU worker was replaced (new Colab URL in Settings). "
                                         "Press Retry to run this capture on the new worker.")
        try:
            resp = requests.get(f"{base}/api/spaces/{rid}", timeout=30)
            if resp.status_code == 404:
                raise pipeline.PipelineError("The GPU worker lost this job (Colab session restarted?). Press Retry.")
            if "json" not in resp.headers.get("content-type", ""):
                raise ValueError(f"HTTP {resp.status_code}, not a Parallax worker response "
                                 "(tunnel closed or Colab runtime stopped?)")
            remote = resp.json()["job"]
            last_ok = time.time()
        except pipeline.PipelineError:
            raise
        except Exception as e:  # noqa: BLE001 — tunnels hiccup; keep polling for a while
            if time.time() - last_ok > 180:
                raise pipeline.PipelineError("GPU worker unreachable for 3 minutes. If Colab restarted, run cell 5 "
                                             "again, paste the new URL/token in Settings, then press Retry.")
            job.log(f"(worker unreachable, retrying: {str(e)[:120]})")
            continue
        with job.lock:
            job.stages = remote["stages"]
        new = remote["logCount"] - seen
        for line in remote["log"][-new:] if new > 0 else []:
            job.log(line)
        seen = remote["logCount"]
        job.save()
        if remote["state"] in ("failed", "cancelled"):
            raise pipeline.PipelineError(f"GPU worker: {remote['error']}")
        if remote["state"] == "done":
            break

    job.log("Downloading finished scene from GPU worker")
    r = requests.get(f"{base}/api/spaces/{rid}/download", timeout=3600)
    r.raise_for_status()
    out = os.path.join(space_dir(sid), "scene")
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        z.extractall(out)
    job.log(f"Scene received ({len(r.content) / 1e6:.1f} MB)")


# ── API ───────────────────────────────────────────────────────────────────────

def space_summary(sid, sample=False):
    sdir = os.path.join(SAMPLES, sid) if sample else scene_dir(sid)
    manifest = read_json(os.path.join(sdir, "scene.json"), {})
    meta = {} if sample else read_json(os.path.join(space_dir(sid), "meta.json"), {})
    job = None if sample else get_job(sid).to_dict(log_tail=0)
    pois = read_json(os.path.join(sdir, "pois.json"), []) or []
    return {
        "id": sid, "sample": sample,
        "name": meta.get("name") or manifest.get("name") or sid,
        "created": meta.get("created"), "preset": meta.get("preset"),
        "ready": bool(manifest), "pois": len(pois),
        "splats": (manifest.get("pipeline") or {}).get("splats"),
        "area": _area(sdir, manifest) if manifest else None,
        "warnings": (manifest.get("quality") or {}).get("warnings", []),
        "mesh": bool(manifest.get("mesh")), "milestone": manifest.get("milestone"),
        "objects": len(manifest.get("assets") or []), "verification": manifest.get("verification"),
        "hasLayout": (not sample) and os.path.exists(os.path.join(WORK, sid, "understand", "scene_graph.json")),
        "hasEdits": os.path.exists(os.path.join(sdir, "edits.json")),
        "job": job,
    }


def _area(sdir, manifest):
    """Floor area in m²: the plan's measured floor. Older splat-only spaces have no plan, so they fall back to the
    walkable cells of the nav grid, which leave out the floor under furniture (a bedroom read 8.8 against 13.4)."""
    if manifest.get("units") == "reconstruction":
        return None
    floor = (manifest.get("room") or {}).get("floor_area")
    if floor:
        return round(floor, 1)
    nav = read_json(os.path.join(sdir, "nav.json"))
    if not nav or nav.get("collisionChecked") is False:
        return None
    import base64
    data = base64.b64decode(nav["data"])
    return round(sum(1 for b in data if b & 1) * nav["cellSize"] ** 2, 1)


@app.get("/api/health")
def health():
    s = settings()
    return {"ok": True, "instance": INSTANCE, "capabilities": {**pipeline.capabilities(), "remoteRender": _remote_render()},
            "tokenRequired": bool(TOKEN),
            "gpuWorker": s.get("gpuWorkerUrl") or None}


@app.get("/api/settings")
def get_settings():
    s = settings()
    return {"gpuWorkerUrl": s.get("gpuWorkerUrl", ""), "hasWorkerToken": bool(s.get("gpuWorkerToken"))}


@app.put("/api/settings")
async def put_settings(request: Request):
    require_token(request)
    body = await request.json()
    s = settings()
    url = (body.get("gpuWorkerUrl") or "").strip()
    if url and not re.match(r"^https?://", url):
        raise HTTPException(400, "Worker URL must start with https://")
    s["gpuWorkerUrl"] = url
    if "gpuWorkerToken" in body:
        s["gpuWorkerToken"] = (body.get("gpuWorkerToken") or "").strip()
    write_json(SETTINGS_FILE, s)
    status = None
    if url:
        import requests
        try:
            # off the event loop, so a URL pointing back at this server can still be answered
            h = (await run_in_threadpool(requests.get, url.rstrip("/") + "/api/health", timeout=15)).json()
            status = {"reachable": True, "canReconstruct": h["capabilities"]["canReconstruct"]}
        except Exception as e:  # noqa: BLE001
            status = {"reachable": False, "error": str(e)[:200]}
        if status.get("reachable") and h.get("instance") == INSTANCE:
            s["gpuWorkerUrl"] = ""
            write_json(SETTINGS_FILE, s)
            raise HTTPException(400, "That URL is this server. Leave the GPU worker empty when the server runs on the GPU machine.")
    return {"ok": True, "worker": status}


@app.get("/api/spaces")
def list_spaces():
    items = []
    for sid in sorted(os.listdir(SPACES)):
        if os.path.isdir(os.path.join(SPACES, sid)) and ID_RE.match(sid):
            items.append(space_summary(sid))
    items.sort(key=lambda x: -(x["created"] or 0))
    if os.path.isdir(SAMPLES):
        items += [space_summary(s, sample=True) for s in sorted(os.listdir(SAMPLES))
                  if os.path.exists(os.path.join(SAMPLES, s, "scene.json"))]
    return items


@app.post("/api/spaces")
async def create_space(request: Request):
    require_token(request)
    body = await request.json()
    pose_source = body.get("poseRecoveryFrom")
    if pose_source:
        if not isinstance(pose_source, str):
            raise HTTPException(400, "poseRecoveryFrom must be a space ID")
        check_id(pose_source)
        if not os.path.isfile(os.path.join(WORK, pose_source, "processed", "colmap", "database.db")):
            raise HTTPException(400, "The source build has no saved COLMAP database")
        if not pipeline.PRESETS.get(body.get("preset"), {}).get("photo"):
            raise HTTPException(400, "Fragment recovery requires a photographic preset")
    name = (body.get("name") or "Untitled space").strip()[:80]
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "space"
    sid = f"{slug}-{secrets.token_hex(2)}"
    os.makedirs(os.path.join(space_dir(sid), "upload"))
    preset = body.get("preset") if body.get("preset") in pipeline.PRESETS else "clean"
    meta = {"name": name, "preset": preset, "created": time.time(), "review": bool(body.get("review", preset in ("clean", "twin"))),
            "captureHeight": float(body.get("captureHeight") or 1.4),
            "scale": float(body["scale"]) if body.get("scale") else None,
            "up": body.get("up") or None}
    if pose_source:
        meta["poseRecoveryFrom"] = pose_source
    write_json(os.path.join(space_dir(sid), "meta.json"), meta)
    get_job(sid).save(force=True)
    return {"id": sid}


@app.put("/api/spaces/{sid}/upload")
async def upload(sid: str, request: Request, filename: str):
    require_token(request)
    up = os.path.join(space_dir(sid), "upload")
    if not os.path.isdir(up):
        raise HTTPException(404, "unknown space")
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(filename))[-100:] or "capture"
    ext = os.path.splitext(safe)[1].lower()
    if ext not in pipeline.VIDEO_EXT | {".zip", ".ply"}:
        raise HTTPException(400, "Upload a video, a zip of photos, a .ply splat or a scene zip")
    for f in os.listdir(up):
        os.remove(os.path.join(up, f))
    part = os.path.join(up, safe + ".part")
    n = 0
    with open(part, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
            n += len(chunk)
    os.replace(part, os.path.join(up, safe))
    try:
        pipeline.input_kind(os.path.join(up, safe))
    except (pipeline.PipelineError, zipfile.BadZipFile) as e:
        os.remove(os.path.join(up, safe))
        raise HTTPException(400, str(e))
    return {"ok": True, "bytes": n, "kind": pipeline.input_kind(os.path.join(up, safe))}


@app.post("/api/spaces/{sid}/start")
def start(sid: str, request: Request):
    require_token(request)
    job = get_job(sid)
    if job.state in ("queued", "running"):
        return {"ok": True, "state": job.state}
    if not find_upload(sid):
        raise HTTPException(400, "Upload a capture first")
    job.reset()
    job.state = "queued"
    job.save(force=True)
    QUEUE.put(sid)
    return {"ok": True, "state": "queued"}


@app.get("/api/spaces/{sid}")
def get_space(sid: str):
    sample = not os.path.isdir(space_dir(sid)) and os.path.isdir(os.path.join(SAMPLES, sid))
    if not sample and not os.path.isdir(space_dir(sid)):
        raise HTTPException(404, "unknown space")
    out = space_summary(sid, sample)
    if not sample:
        out["job"] = get_job(sid).to_dict(log_tail=150)
    return out


@app.patch("/api/spaces/{sid}")
async def rename(sid: str, request: Request):
    require_token(request)
    body = await request.json()
    meta_path = os.path.join(space_dir(sid), "meta.json")
    meta = read_json(meta_path)
    if meta is None:
        raise HTTPException(404, "unknown space")
    meta["name"] = (body.get("name") or meta["name"]).strip()[:80]
    write_json(meta_path, meta)
    manifest_path = os.path.join(scene_dir(sid), "scene.json")
    manifest = read_json(manifest_path)
    if manifest and scene_dir(sid).startswith(SPACES):
        manifest["name"] = meta["name"]
        write_json(manifest_path, manifest)
    return {"ok": True}


@app.post("/api/spaces/{sid}/cancel")
def cancel(sid: str, request: Request):
    require_token(request)
    job = get_job(sid)
    if job.state == "queued":
        job.state, job.error = "cancelled", "Cancelled before it started"
        job.save(force=True)
    elif job.state == "running":
        job.cancel()
    return {"ok": True, "state": job.state}


@app.delete("/api/spaces/{sid}")
def delete_space(sid: str, request: Request):
    require_token(request)
    job = get_job(sid)
    if job.state in ("queued", "running"):
        job.cancel()
        job.state = "cancelled"
        for _ in range(50):  # give the tool a moment to exit before removing its files
            if not job.proc:
                break
            time.sleep(0.1)
    shutil.rmtree(space_dir(sid), ignore_errors=True)
    shutil.rmtree(os.path.join(WORK, check_id(sid)), ignore_errors=True)
    JOBS.pop(sid, None)
    return {"ok": True}


@app.put("/api/spaces/{sid}/pois")
async def save_pois(sid: str, request: Request):
    require_token(request)
    d = scene_dir(sid)
    if not d.startswith(SPACES):
        raise HTTPException(403, "Samples are read-only — export pois.json instead")
    if not os.path.exists(os.path.join(d, "scene.json")):
        raise HTTPException(404, "space has no scene yet")
    pois = await request.json()
    if not isinstance(pois, list) or not all(isinstance(p, dict) and p.get("name") and len(p.get("position", [])) == 3 for p in pois):
        raise HTTPException(400, "expected a list of POIs with name and position")
    write_json(os.path.join(d, "pois.json"), pois)
    return {"ok": True, "count": len(pois)}


@app.get("/api/spaces/{sid}/download")
def download(sid: str):
    d = scene_dir(sid)
    if not os.path.exists(os.path.join(d, "scene.json")):
        raise HTTPException(404, "space has no scene yet")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for f in SCENE_FILES:
            if os.path.exists(os.path.join(d, f)):
                z.write(os.path.join(d, f), f)
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{sid}.zip"'})


_REMOTE = None


def _remote_render():
    global _REMOTE
    if _REMOTE is None:
        _REMOTE = render.available()
    return _REMOTE


@app.websocket("/api/render/{sid}")
async def render_stream(ws: WebSocket, sid: str):
    """Render the space on this machine's GPU: the browser sends its camera, gets a JPEG back."""
    if TOKEN and ws.query_params.get("token") != TOKEN:      # it costs GPU time: not for anyone who finds the URL
        await ws.close(code=4003, reason="token required")
        return
    await ws.accept()
    try:
        if not _remote_render():
            await ws.close(code=4001, reason="no GPU renderer on this server")
            return
        sdir = scene_dir(sid)
        t = await run_in_threadpool(render.scene, sdir)
        while True:
            cam = json.loads(await ws.receive_text())
            jpg = await run_in_threadpool(render.render_jpeg, t, cam["m"], cam.get("fov", 72), cam["w"], cam["h"],
                                          int(cam.get("q", 82)))
            await ws.send_bytes(jpg)
    except WebSocketDisconnect:
        pass
    except HTTPException:
        await ws.close(code=4004, reason="unknown space")


# ── editable steps: the plan (layout) and 3D edits ───────────────────────────

def _understand(sid):
    return os.path.join(WORK, check_id(sid), "understand")


def _graph(sid):
    g = read_json(os.path.join(_understand(sid), "scene_graph.json"))
    if g is None:
        raise HTTPException(404, "This space has no layout yet (it is made by the “Layout engineer” step)")
    return layout_api.upgrade(g)


@app.get("/api/spaces/{sid}/layout")
async def get_layout(sid: str):
    g = _graph(sid)
    und = _understand(sid)
    processed = os.path.join(WORK, sid, "processed")
    import numpy as np
    T = np.array(g["world_from_vggt"])
    bg_png, bg_json = os.path.join(und, "plan_bg.png"), os.path.join(und, "plan_bg.json")
    if not os.path.exists(bg_png) and os.path.exists(os.path.join(processed, "transforms.json")):
        try:
            await run_in_threadpool(layout_api.background, processed, T, bg_png, bg_json)
        except Exception as e:  # noqa: BLE001 — the editor works without it
            print("plan background failed:", e)
    bg = read_json(bg_json)
    job = get_job(sid)
    return {"graph": g, "state": job.state, "editable": True,
            "background": {"url": f"/api/spaces/{sid}/layout/views/plan_bg.png", "bounds": bg["bounds"]} if bg else None,
            "cameras": await run_in_threadpool(layout_api.cameras, processed, T),
            "viewsBase": f"/api/spaces/{sid}/layout/views/"}


@app.put("/api/spaces/{sid}/layout")
async def put_layout(sid: str, request: Request):
    require_token(request)
    g = await request.json()
    if not isinstance(g, dict) or not isinstance(g.get("objects"), list) or "room" not in g:
        raise HTTPException(400, "expected a scene graph with room and objects")
    for o in g["objects"]:
        if not (isinstance(o, dict) and o.get("id") and o.get("label") and len(o.get("center", [])) == 3
                and len(o.get("size", [])) == 3 and isinstance(o.get("yaw", 0), (int, float))):
            raise HTTPException(400, f"bad object: {str(o)[:120]}")
    und = _understand(sid)
    path = os.path.join(und, "scene_graph.json")
    if not os.path.exists(path):
        raise HTTPException(404, "no layout to edit")
    orig = os.path.join(und, "scene_graph.orig.json")
    if not os.path.exists(orig):
        shutil.copy(path, orig)                    # the engineer's original plan, kept once
    g = layout_api.upgrade(g)
    g["edited"] = True
    g["edited_at"] = time.time()
    write_json(path, g)
    return {"ok": True, "objects": len(g["objects"])}


@app.get("/api/spaces/{sid}/layout/views/{name}")
def layout_view(sid: str, name: str):
    if not re.match(r"^[A-Za-z0-9_.-]+\.(png|jpg)$", name):
        raise HTTPException(404)
    und = _understand(sid)
    path = os.path.join(und, name) if name.startswith("plan_bg") else os.path.join(und, "views", name)
    if not os.path.exists(path):
        raise HTTPException(404)
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


@app.get("/api/spaces/{sid}/layout/check/{oid}.jpg")
async def layout_check(sid: str, oid: str, cx: float, cy: float, cz: float, w: float, h: float, d: float, yaw: float):
    g = _graph(sid)
    obj = next((o for o in g["objects"] if o.get("id") == oid), None)
    jpg = await run_in_threadpool(layout_api.check_image, os.path.join(WORK, sid, "processed"), g, obj,
                                  {"center": [cx, cy, cz], "size": [w, h, d], "yaw": yaw})
    return StreamingResponse(io.BytesIO(jpg), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _queue_from(sid, stages):
    """Re-run the job from the given stages on (finished stages before them are skipped by the pipeline)."""
    job = get_job(sid)
    if job.state in ("queued", "running"):
        raise HTTPException(409, "This space is already processing")
    if not find_upload(sid):
        raise HTTPException(400, "The original capture is missing, so this space can't be rebuilt")
    with job.lock:
        for k in stages:
            if k in job.stages:
                job.stages[k].update(state="pending", detail="", progress=0)
    job.reset()
    job.state = "queued"
    job.save(force=True)
    QUEUE.put(sid)
    return {"ok": True, "state": "queued"}


@app.post("/api/spaces/{sid}/layout/approve")
def approve_layout(sid: str, request: Request):
    require_token(request)
    path = os.path.join(_understand(sid), "scene_graph.json")
    g = read_json(path)
    if g is None:
        raise HTTPException(404, "no layout")
    g["approved"] = True
    write_json(path, g)
    return _queue_from(sid, ["objects", "physics", "space"])


@app.post("/api/spaces/{sid}/rebuild")
def rebuild(sid: str, request: Request):
    """Build the 3D scene again from the (edited) plan. Generated references and assets are cached per object, so
    only placement and new objects cost time."""
    require_token(request)
    path = os.path.join(_understand(sid), "scene_graph.json")
    g = read_json(path)
    if g is None:
        raise HTTPException(404, "no layout")
    g["approved"] = True
    g["meshes"] = True          # world spaces: generate the objects flagged needs_mesh (all of them only with PARALLAX_GENERATE_ALL=1)
    write_json(path, g)
    ed = os.path.join(scene_dir(sid), "edits.json")
    if os.path.exists(ed):                       # 3D tweaks were made on the old build; kept aside, not lost
        os.replace(ed, os.path.join(scene_dir(sid), f"edits.before-rebuild-{int(time.time())}.json"))
    comp = os.path.join(WORK, sid, "composed")
    for f in ("scene.glb", "scene.json", "physics.json", "nav.json", "pois.json", "floorplan.png"):
        try:
            os.remove(os.path.join(comp, f))
        except OSError:
            pass
    return _queue_from(sid, ["objects", "physics", "space"])


@app.put("/api/spaces/{sid}/edits")
async def put_edits(sid: str, request: Request):
    require_token(request)
    d = scene_dir(sid)
    if not d.startswith(SPACES) or not os.path.exists(os.path.join(d, "scene.json")):
        raise HTTPException(404, "space has no editable scene")
    e = await request.json()
    if not isinstance(e, dict) or not isinstance(e.get("nodes", {}), dict):
        raise HTTPException(400, "expected {version, nodes, added}")
    e["saved_at"] = time.time()
    write_json(os.path.join(d, "edits.json"), e)
    return {"ok": True}


PREVIEWS = {"frames.jpg", "poses.jpg", "train.jpg", "train.json", "detect.jpg", "plan.jpg", "scene.jpg", "build.jpg",
            "quality.jpg", "quality.json"}


@app.get("/api/spaces/{sid}/preview/{name}")
def preview(sid: str, name: str):
    """Live view of a running job: kept frames, camera poses (top view), training renders."""
    if name not in PREVIEWS:
        raise HTTPException(404)
    path = os.path.join(WORK, check_id(sid), "preview", name)
    if not os.path.exists(path):
        raise HTTPException(404)
    return FileResponse(path, headers={"Cache-Control": "no-store"})


@app.get("/scenes/{sid}/{name}")
def scene_file(sid: str, name: str):
    if name not in SCENE_FILES:
        raise HTTPException(404)
    path = os.path.join(scene_dir(sid), name)
    if not os.path.exists(path):
        raise HTTPException(404)
    media = "application/octet-stream" if name.endswith(".splat") else ("model/gltf-binary" if name.endswith(".glb") else None)
    return FileResponse(path, media_type=media, headers={"Cache-Control": "no-cache"})


# ── frontend ──────────────────────────────────────────────────────────────────

# /spaces/<id>[/layout]: the static export builds these pages once (id "_"); every space is served that page and the
# engine reads its id from the path
@app.get("/spaces/{sid}")
def space_page(sid: str):
    check_id(sid)
    return FileResponse(os.path.join(DIST, "spaces", "_.html"), media_type="text/html")


@app.get("/spaces/{sid}/layout")
def space_layout_page(sid: str):
    check_id(sid)
    return FileResponse(os.path.join(DIST, "spaces", "_", "layout.html"), media_type="text/html")


if os.path.isdir(DIST):
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
else:
    @app.get("/")
    def no_build():
        return JSONResponse({"error": "Frontend not built. Run: cd web && npm install && npm run build"}, 503)


# ── startup ───────────────────────────────────────────────────────────────────

@app.on_event("startup")
def startup():
    # Jobs that were running when the server stopped are marked failed (Retry resumes them).
    for sid in os.listdir(SPACES):
        if ID_RE.match(sid) and os.path.isdir(os.path.join(SPACES, sid)):
            job = get_job(sid)
            if job.state in ("queued", "running"):
                # interrupted by a restart or reboot: resume automatically — finished stages and every cached
                # intermediate (frames, poses, detections, references, generated assets) are reused
                job.log("↻ Server restarted — resuming where it stopped")
                job.reset()
                job.state = "queued"
                job.save(force=True)
                QUEUE.put(sid)
    threading.Thread(target=worker_loop, daemon=True).start()
