"""Public scene gateway with authenticated build API access."""
import hmac
import json
import os
from pathlib import Path
from urllib.parse import urlencode

import httpx
import websockets
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from .photo_nav import prepare
from .public_progress import (router as progress_router, ALLOWED as SHARED_JOBS, BACKEND,
                              preview as shared_preview, shared_status)

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / 'code/web/dist'
SID = os.environ['PARALLAX_SHARE_SCENE']
SCENE = ROOT / 'spaces' / SID / 'scene'
OVERLAY = ROOT / 'work' / SID / 'public-viewer'
TOKEN = (ROOT / 'token').read_text().strip()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(progress_router)
HOME_SITE = Path(os.environ.get('PARALLAX_SHARE_HOME', ROOT / 'judge-home'))
ROOM = 'our-home-bedroom-4b58'
HOME_JOBS = tuple(sid for sid in os.environ.get('PARALLAX_SHARE_HOME_JOBS', '').split(',')
                  if sid in SHARED_JOBS)
PUBLIC_ORIGIN = os.environ.get('PARALLAX_SHARE_PUBLIC_ORIGIN', '').rstrip('/')

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get('PARALLAX_SHARE_ORIGINS', 'http://localhost:3000').split(','),
    allow_methods=['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS'],
    allow_headers=['X-Namma-Token', 'Content-Type'],
)



@app.post('/_prepare')
async def build_navigation(request: Request):
    if request.headers.get('x-namma-token') != TOKEN:
        raise HTTPException(403)
    return await run_in_threadpool(prepare, SCENE, OVERLAY)


def allowed_scene(sid):
    if sid != SID and sid not in SHARED_JOBS:
        raise HTTPException(404)
    directory = ROOT / 'spaces' / sid / 'scene'
    if not (directory / 'scene.json').is_file():
        raise HTTPException(404, 'Scene is not published yet')
    return directory, ROOT / 'work' / sid / 'public-viewer'


@app.get('/')
def home():
    return RedirectResponse(f'/spaces/{SID}?render=thor')


@app.get('/config.json')
def config():
    return {}


@app.get('/api/health')
async def health():
    async with httpx.AsyncClient(timeout=5) as client:
        try:
            response = await client.get(f'{BACKEND}/api/health')
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(503, 'Thor backend is unavailable') from exc
    data = response.json()
    return {key: data[key] for key in ('ok', 'capabilities', 'tokenRequired') if key in data}


@app.get('/documents/parallax-technical-abstract-2026-11-01.pdf')
def technical_abstract():
    # Publish only this reviewed artifact, never arbitrary workspace documents.
    path = ROOT / 'code/docs/technical-abstract-2026-11-01/Parallax_Technical_Abstract.pdf'
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type='application/pdf',
                        filename='Parallax_Technical_Abstract_2026-11-01.pdf',
                        content_disposition_type='inline', headers={'Cache-Control': 'public, max-age=300'})


VIDEO = ROOT / 'exports/drive-walkthrough-2026-11-01'


@app.get('/videos/drive-walkthrough')
def walkthrough_page():
    return FileResponse(ROOT / 'code/web/public-video.html')


@app.get('/videos/drive-walkthrough/status')
def walkthrough_status():
    from fastapi.responses import JSONResponse
    path = VIDEO / 'status.json'
    data = json.loads(path.read_text()) if path.is_file() else {'state': 'preparing'}
    public = {key: data[key] for key in ('state', 'scene', 'fps', 'resolution', 'phase',
              'completedFrames', 'totalFrames', 'encodedFrames', 'startedAt', 'updatedAt', 'renderFramesPerSecond') if key in data}
    public.update(previewReady=(VIDEO / 'preview.jpg').is_file(), demoReady=(VIDEO / 'demo.mp4').is_file(),
                  tourReady=(VIDEO / 'walkthrough.mp4').is_file())
    return JSONResponse(public, headers={'Cache-Control': 'no-store'})


@app.get('/videos/drive-walkthrough/{name}')
def walkthrough_asset(name: str):
    if name not in {'demo.mp4', 'walkthrough.mp4', 'preview.jpg', 'captions.vtt', 'links.pdf'}:
        raise HTTPException(404)
    path = VIDEO / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, headers={'Cache-Control': 'no-cache'})


SUBMISSION = ROOT / 'exports/final-submission-2026-11-01'


def submission_release(release):
    metadata = SUBMISSION / 'release.json'
    if not metadata.is_file() or release != json.loads(metadata.read_text()).get('id'):
        raise HTTPException(404)
    return SUBMISSION


@app.get('/submission/{release}')
def submission_page(release: str):
    directory = submission_release(release)
    return FileResponse(directory / 'release-page.html', headers={'Cache-Control': 'no-store', 'X-Robots-Tag': 'noindex, nofollow'})


@app.get('/submission/{release}/{name}')
def submission_artifact(release: str, name: str):
    directory = submission_release(release)
    artifacts = {
        'bundle.zip': directory / 'Parallax_Round1_TM-2A98A01FC29.zip',
        'index.pdf': directory / 'package/00_Additional_Links_and_Prototypes.pdf',
        'abstract.pdf': directory / 'package/01_Technical_Abstract/Parallax_Technical_Abstract.pdf',
        'source.zip': directory / 'package/03_Source_Code/Parallax_Source_Code.zip',
        'viewer.zip': directory / 'package/05_Viewer_Backup/Parallax_Indoor_Viewer.zip',
        'demo.mp4': directory / 'package/02_Demonstration/Parallax_Demo_1080p60.mp4',
        'walkthrough.mp4': directory / 'package/07_Supplementary/Mazda_Clean_Walkthrough_1080p60.mp4',
        'captions.vtt': directory / 'package/02_Demonstration/English_Captions.vtt',
    }
    path = artifacts.get(name)
    if path is None or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=path.name,
                        content_disposition_type='attachment' if path.suffix == '.zip' else 'inline',
                        headers={'Cache-Control': 'no-store', 'X-Robots-Tag': 'noindex, nofollow'})


def bundled_spaces():
    index = HOME_SITE / 'scenes/index.json'
    if index.is_file():
        return [dict(item, local=True) for item in json.loads(index.read_text())
                if item['id'] in {SID, ROOM}]
    return [dict(id=SID, sample=True, ready=True, name='Drive — Mazda')]


async def live_summary(sid):
    status = await shared_status(sid)
    job = status['job']
    return {'id': sid, 'name': status['name'], 'ready': status['viewReady'],
            'sample': True, 'local': False, 'job': job, 'created': job.get('started')}


@app.get('/api/spaces')
async def home_spaces():
    items = bundled_spaces()
    for sid in HOME_JOBS:
        try:
            items.append(await live_summary(sid))
        except HTTPException as error:
            if error.status_code != 503:
                raise
    return items


@app.get('/api/spaces/{sid}')
async def info(sid: str, request: Request):
    if sid in SHARED_JOBS:
        return await live_summary(sid)
    summary = next((item for item in bundled_spaces() if item['id'] == sid), None)
    if summary:
        return summary
    return await authenticated_backend(f'spaces/{sid}', request)


@app.get('/api/spaces/{sid}/preview/{asset_name}')
async def dashboard_preview(sid: str, asset_name: str, request: Request):
    if sid not in SHARED_JOBS:
        return await authenticated_backend(f'spaces/{sid}/preview/{asset_name}', request)
    if asset_name == 'train.json':
        return (await shared_status(sid)).get('activity') or {}
    return shared_preview(sid, asset_name)


@app.api_route('/api/{path:path}', methods=['GET', 'POST', 'PUT', 'PATCH', 'DELETE'])
async def authenticated_backend(path: str, request: Request):
    supplied = request.headers.get('x-namma-token', '')
    if not TOKEN or not hmac.compare_digest(supplied.encode(), TOKEN.encode()):
        raise HTTPException(403, 'Backend token required')
    if any(part in {'', '.', '..'} for part in path.split('/')) or any(c in path for c in '?%#\\'):
        raise HTTPException(404)
    headers = {'X-Namma-Token': supplied}
    if 'content-type' in request.headers:
        headers['Content-Type'] = request.headers['content-type']
    try:
        async with httpx.AsyncClient(timeout=3600) as client:
            response = await client.request(request.method, f'{BACKEND}/api/{path}',
                                            params=request.query_params, headers=headers,
                                            content=request.stream())
    except httpx.HTTPError as exc:
        raise HTTPException(502, 'Thor backend request failed') from exc
    return Response(response.content, status_code=response.status_code,
                    media_type=response.headers.get('content-type'))


@app.websocket('/api/render/{sid}')
async def render(ws: WebSocket, sid: str):
    try:
        allowed_scene(sid)
    except HTTPException:
        await ws.close(code=4004)
        return
    await ws.accept()
    try:
        async with websockets.connect('ws' + BACKEND.removeprefix('http') + '/api/render/' + sid + '?' + urlencode({'token': TOKEN}),
                                      max_size=16 * 1024 * 1024, open_timeout=90) as upstream:
            while True:
                camera = json.loads(await ws.receive_text())
                # Bound public GPU work and keep each connection to one frame in flight.
                camera['w'] = max(16, min(int(camera.get('w', 1280)), 1920))
                camera['h'] = max(16, min(int(camera.get('h', 720)), 1080))
                camera['q'] = max(40, min(int(camera.get('q', 82)), 92))
                await upstream.send(json.dumps(camera))
                await ws.send_bytes(await upstream.recv())
    except Exception:
        try:
            await ws.close(code=1011, reason='Renderer disconnected; reconnecting')
        except Exception:
            pass


@app.get('/scenes/{sid}/{name}')
def asset(sid: str, name: str):
    directory, overlay = allowed_scene(sid)
    if name not in {'scene.json', 'nav.json', 'pois.json', 'thumbnail.jpg', 'floorplan.png', 'scene.spz'}:
        raise HTTPException(404)
    path = overlay / name if name in {'scene.json', 'nav.json', 'scene.spz'} and (overlay / name).is_file() else directory / name
    if not path.is_file():
        raise HTTPException(404)
    if name == 'scene.json' and sid in HOME_JOBS and PUBLIC_ORIGIN:
        from fastapi.responses import JSONResponse
        manifest = json.loads(path.read_text())
        manifest['renderEndpoint'] = f'{PUBLIC_ORIGIN}/api/render/{sid}'
        return JSONResponse(manifest, headers={'Cache-Control': 'no-cache'})
    return FileResponse(path, headers={'Cache-Control': 'no-cache'})


@app.get('/spaces/{sid}')
def viewer(sid: str):
    allowed_scene(sid)
    return FileResponse(DIST / 'spaces/_.html')


@app.get('/{path:path}')
def static(path: str):
    file = (DIST / path).resolve()
    if not file.is_relative_to(DIST.resolve()) or not file.is_file() or not (path.startswith('_next/') or path in {'icon.svg', 'favicon.ico'}):
        raise HTTPException(404)
    return FileResponse(file)
