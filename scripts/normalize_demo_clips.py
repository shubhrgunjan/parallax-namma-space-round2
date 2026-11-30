"""Normalize mixed JPEG/source/UI chapter clips to browser-friendly BT.709 video."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


def normalize(root, out, source):
    ff=root/'env/bin/ffmpeg';fp=root/'env/bin/ffprobe';folder=out/'normalized';folder.mkdir(exist_ok=True)
    target=folder/source.name;record=target.with_suffix('.json')
    with target.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        signature=dict(bytes=source.stat().st_size,modifiedNs=source.stat().st_mtime_ns)
        def decoded(path):
            result=subprocess.run([str(ff),'-v','error','-xerror','-threads','2','-i',str(path),'-an','-f','null','-'],
                                  stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            return result.returncode==0
        if target.exists() and record.exists():
            cached=json.loads(record.read_text())
            if cached.get('source')==signature:
                if cached.get('decodeVerified'):return target
                if decoded(target):
                    cached['decodeVerified']=True;record.write_text(json.dumps(cached,indent=2));return target
                target.unlink();record.unlink()
        meta=json.loads(subprocess.check_output([str(fp),'-v','error','-show_streams','-of','json',str(source)]))
        stream=next(s for s in meta['streams'] if s['codec_type']=='video')
        matrix='bt709' if stream.get('color_space')=='bt709' else 'bt601'
        input_range='full' if stream.get('color_range')=='pc' else 'tv'
        filters=f'scale=in_color_matrix={matrix}:out_color_matrix=bt709:in_range={input_range}:out_range=tv,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709'
        # An interrupted encoder may still be finalizing after its parent exits.
        # A per-process temporary file prevents a resumed writer sharing its inode.
        temporary=target.with_name(target.stem+f'.partial-{os.getpid()}.mp4')
        command=[ff,'-hide_banner','-loglevel','warning','-y','-i',source,'-vf',filters,'-an','-c:v','libx264','-preset','veryfast','-crf','14','-pix_fmt','yuv420p','-threads','8','-video_track_timescale','15360','-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',temporary]
        with (out/'normalization.log').open('ab') as log:subprocess.run([str(x) for x in command],check=True,stdout=log,stderr=log)
        after=json.loads(subprocess.check_output([str(fp),'-v','error','-show_streams','-of','json',str(temporary)]))['streams'][0]
        assert after['nb_frames']==stream['nb_frames'] and after['r_frame_rate']=='60/1'
        assert after.get('color_range')=='tv' and after.get('color_space')=='bt709'
        if not decoded(temporary):raise RuntimeError('Normalized clip failed its complete decode: '+source.name)
        temporary.replace(target);record.write_text(json.dumps(dict(source=signature,inputMatrix=matrix,inputRange=input_range,outputMatrix='bt709',outputRange='tv',frames=int(after['nb_frames']),decodeVerified=True),indent=2))
        return target


def main(a):
    inputs=[a.out/f'hero-{n:03d}.mp4' for n in (0,10)]+[a.out/f'tour-{n:03d}.mp4' for n in range(0,120,10)]
    inputs += [a.out/'parts'/f'{name}.mp4' for name in ['scope','drive-capture','bedroom-capture','bedroom-plan','bedroom-evidence','pipeline','evidence','web-ui','end']]
    done=set()
    while len(done)<len(inputs):
        for path in inputs:
            if path not in done and path.exists():
                normalize(a.root,a.out,path);done.add(path);print('Normalized',path.name,len(done),'/',len(inputs),flush=True)
        if len(done)<len(inputs):time.sleep(3)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
