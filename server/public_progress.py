"""Explicitly shared, read-only job status; never forwards writes or credentials."""
import json
import os
from pathlib import Path
import time

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[2]
BACKEND = os.environ.get('PARALLAX_SHARE_BACKEND', 'http://127.0.0.1:8765').rstrip('/')
ALLOWED = frozenset(filter(None, os.environ.get('PARALLAX_SHARE_JOBS', '').split(',')))
PREVIEWS = {'frames.jpg', 'poses.jpg', 'train.jpg', 'quality.jpg'}
router = APIRouter()


def check_job(sid):
    if sid not in ALLOWED:
        raise HTTPException(404, 'This build is not shared')


def sanitize(value, token):
    if isinstance(value, str):
        return value.replace(token, '[redacted]') if token else value
    if isinstance(value, dict):
        return {key: sanitize(item, token) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize(item, token) for item in value]
    return value


def apply_external_pose_recovery(job, heartbeat_path):
    """Show an active operator recovery while the worker awaits verified cameras."""
    poses = job.get('stages', {}).get('poses') or {}
    if job.get('state') != 'failed' or poses.get('state') != 'failed':
        return False
    try:
        heartbeat = json.loads(heartbeat_path.read_text())
        started = float(heartbeat['startedAt'])
        updated = float(heartbeat['updatedAt'])
        detail = heartbeat['detail']
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if not (poses.get('started', 0) < started <= updated <= time.time() <= updated + 30):
        return False
    if not isinstance(detail, str) or not detail:
        return False
    job.update(state='running', finished=None, error=None)
    poses.update(state='running', started=started, ended=None, progress=0, detail=detail)
    poses.pop('lastActivityAt', None)
    return True


@router.get('/progress/{sid}')
def page(sid: str):
    check_job(sid)
    return FileResponse(ROOT / 'code/web/public-progress.html', headers={'Cache-Control': 'no-store'})


@router.get('/progress-assets/{name}')
def script(name: str):
    if name not in {'job-progress.js', 'colmap-activity.js'}:
        raise HTTPException(404)
    return FileResponse(ROOT / 'code/web/lib' / name, media_type='application/javascript')


async def shared_status(sid: str):
    check_job(sid)
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(f'{BACKEND}/api/spaces/{sid}')
            response.raise_for_status()
            space = response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise HTTPException(503, 'Build server temporarily unavailable; retrying') from error
    activity_file = ROOT / 'work' / sid / 'preview/train.json'
    try:
        activity = json.loads(activity_file.read_text())
    except (OSError, ValueError):
        activity = None
    job = space.get('job') or {}
    if apply_external_pose_recovery(job, activity_file.parent / 'external-pose-recovery.json'):
        activity = None
    # Deliberately choose fields instead of proxying the complete internal API.
    public = {'id': sid, 'name': space.get('name', 'Shared build'),
              'viewReady': job.get('state') == 'done' and
                           (ROOT / 'spaces' / sid / 'scene' / 'scene.json').is_file(),
              'job': {key: job.get(key) for key in ('state', 'stages', 'error', 'started', 'finished', 'log', 'logCount')},
              'activity': activity}
    token = (ROOT / 'token').read_text().strip()
    public = sanitize(public, token)
    # Local paths are irrelevant to a remote teammate and can identify the host.
    public = json.loads(json.dumps(public).replace(str(ROOT), '<workspace>'))
    return public


@router.get('/public/jobs/{sid}')
async def status(sid: str):
    from fastapi.responses import JSONResponse
    return JSONResponse(await shared_status(sid), headers={'Cache-Control': 'no-store'})


@router.get('/public/jobs/{sid}/preview/{name}')
def preview(sid: str, name: str):
    check_job(sid)
    if name not in PREVIEWS:
        raise HTTPException(404)
    path = ROOT / 'work' / sid / 'preview' / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, headers={'Cache-Control': 'no-store'})
