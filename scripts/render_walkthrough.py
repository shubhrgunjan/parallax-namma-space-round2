"""Offline camera playback through Parallax's authenticated GPU render API.

All GPU rendering runs on the server; this client plans cameras, receives JPEGs,
and encodes CPU H.264. Output frame timestamps are independent of render speed.
"""
import argparse
import asyncio
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlencode

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp
import websockets

from build_space import load_cameras


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2)); temporary.replace(path)


def camera_path(root, sid):
    work = root / 'work' / sid
    meta = json.loads((work / 'processed/transforms.json').read_text())
    manifest = json.loads((root / 'spaces' / sid / 'scene/scene.json').read_text())
    positions, ups, forwards = load_cameras(str(work/'processed'), str(work/'training'))
    order = sorted(range(len(meta['frames'])), key=lambda i: meta['frames'][i]['file_path'])
    positions, ups, forwards = positions[order], ups[order], forwards[order]
    rotations = np.array([np.column_stack([np.cross(f,u),u,-f]) for u,f in zip(ups,forwards)])
    q = Rotation.from_matrix(rotations).as_quat()
    for i in range(1,len(q)):
        if q[i-1] @ q[i] < 0:q[i] *= -1
    # Smooth small SfM jitter, staying close to observed camera positions.
    positions = gaussian_filter1d(positions,1.4,axis=0,mode='nearest')
    q = gaussian_filter1d(q,1.4,axis=0,mode='nearest');q /= np.linalg.norm(q,axis=1,keepdims=True)
    times = np.linspace(0,1,len(positions))
    xyz = PchipInterpolator(times,positions,axis=0); orient=Slerp(times,Rotation.from_quat(q))
    M=np.asarray(manifest['splatTransform']);scale=np.cbrt(np.linalg.det(M[:3,:3])); sceneR=M[:3,:3]/scale
    fov=float(np.degrees(2*np.arctan(meta['h']/(2*meta['fl_y']))))
    def at(t):
        t=float(np.clip(t,0,1)); matrix=np.eye(4)
        matrix[:3,:3]=sceneR@orient(t).as_matrix();matrix[:3,3]=M[:3,:3]@xyz(t)+M[:3,3]
        return dict(m=matrix.T.reshape(-1).tolist(),fov=fov,w=1920,h=1080,q=95)
    return at, dict(scene=sid,sourceCameras=len(times),fov=fov,smoothingSigmaFrames=1.4,
                    interpolation='PCHIP positions and sign-continuous quaternion Slerp',
                    renderer='Parallax authenticated render API; native full-SH PLY',
                    outputResolution=[1920,1080],recordedFrameRate=60,
                    note='Offline camera replay; output frame rate is not measured interactive GPU throughput.')


async def main_async(a):
    a.out.mkdir(parents=True,exist_ok=True)
    at,plan=camera_path(a.root,a.scene)
    plan['shots'] = [('hero',12,.17,.23)] if a.hero_only else [('hero',12,.17,.23),('tour',a.seconds,.005,.995)]
    save_json(a.out/'render-plan.json',plan)
    token=(a.root/'token').read_text().strip()
    url=a.api.rstrip('/')+'/api/render/'+a.scene+'?'+urlencode({'token':token})
    status={'state':'rendering','scene':a.scene,'fps':a.fps,'resolution':[1920,1080],
            'phase':'Preview cameras' if a.preview else 'Offline full-SH rendering','completedFrames':0,
            'totalFrames':12 if a.preview else (12 if a.hero_only else a.seconds+12)*a.fps,'startedAt':time.time()}
    save_json(a.out/'status.json',status)
    async with websockets.connect(url,max_size=20*1024*1024,open_timeout=120,ping_interval=None) as ws:
        async def frame(t):
            await ws.send(json.dumps(at(t)))
            result=await asyncio.wait_for(ws.recv(),timeout=120)
            if not isinstance(result,bytes) or result[:2]!=b'\xff\xd8':raise RuntimeError('Renderer returned invalid JPEG')
            return result
        if a.preview:
            sheet=Image.new('RGB',(1920,1110),'#10202b');draw=ImageDraw.Draw(sheet)
            for i,t in enumerate(np.linspace(.015,.985,12)):
                jpg=await frame(t);image=Image.open(io.BytesIO(jpg)).convert('RGB')
                image.thumbnail((480,270));x=(i%4)*480;y=(i//4)*370
                sheet.paste(image,(x,y));draw.text((x+8,y+277),f'Camera path {t:.1%}',fill='white')
                status['completedFrames']=i+1;save_json(a.out/'status.json',status)
            sheet.save(a.out/'camera-contact-sheet.jpg',quality=92)
            status['state']='preview-ready';save_json(a.out/'status.json',status)
            return
        # Chunks are atomically published so interrupted recording can resume.
        # Hero is an observed early section; tour traverses the complete capture.
        shots=plan['shots']
        completed=0;started=time.monotonic()
        for label,seconds,lo,hi in shots:
            for chunk_start in range(0,seconds,10):
                length=min(10,seconds-chunk_start);count=length*a.fps
                destination=a.out/f'{label}-{chunk_start:03d}.mp4'
                if destination.exists():completed+=count;continue
                temporary=destination.with_name(destination.stem+'.partial.mp4')
                log=(a.out/'encoder.log').open('ab')
                command=[str(a.root/'env/bin/ffmpeg'),'-hide_banner','-loglevel','warning','-y','-f','image2pipe',
                         '-vcodec','mjpeg','-framerate',str(a.fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast',
                         '-crf','16','-pix_fmt','yuv420p','-threads','4','-movflags','+faststart',str(temporary)]
                process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
                try:
                    for n in range(count):
                        t=lo+(hi-lo)*(chunk_start+n/a.fps)/seconds
                        jpg=await frame(t);process.stdin.write(jpg);completed+=1
                        if completed%60==0:
                            elapsed=time.monotonic()-started
                            status.update(completedFrames=completed,phase=f'Rendering {label}',updatedAt=time.time(),
                                          renderFramesPerSecond=completed/max(elapsed,.1))
                            save_json(a.out/'status.json',status)
                        if completed%120==0:
                            p=a.out/'preview.tmp.jpg';p.write_bytes(jpg);p.replace(a.out/'preview.jpg')
                    process.stdin.close();code=process.wait(timeout=120)
                    if code:raise RuntimeError('Video encoder failed; see encoder.log')
                    temporary.replace(destination)
                except BaseException:
                    process.terminate()
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:process.kill()
                    raise
                finally:log.close()
        status.update(state='rendered',phase='3D clips rendered; assembling demo',completedFrames=completed,updatedAt=time.time())
        save_json(a.out/'status.json',status)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--scene',required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--api',default='ws://127.0.0.1:8765')
    p.add_argument('--preview',action='store_true');p.add_argument('--seconds',type=int,default=120);p.add_argument('--fps',type=int,default=60)
    p.add_argument('--hero-only',action='store_true')
    a=p.parse_args()
    try:asyncio.run(main_async(a))
    except BaseException as error:
        path=a.out/'status.json';data=json.loads(path.read_text()) if path.exists() else {}
        data.update(state='failed',error=f'{type(error).__name__}: {str(error)[:160]}',updatedAt=time.time());save_json(path,data)
        raise

if __name__=='__main__':main()
