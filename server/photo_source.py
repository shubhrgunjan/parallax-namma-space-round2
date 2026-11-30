"""Install verified higher-resolution versions of the same selected camera frames."""
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image


def image_size(path):
    with Image.open(path) as image:
        return image.size


def prepare_source(data_dir):
    root = Path(data_dir)
    options_path = root / 'photo_options.json'
    options = json.loads(options_path.read_text()) if options_path.exists() else {}
    deadline = time.monotonic() + 480
    last_message = 0
    while (root / 'source-upgrade.pending').exists():
        if time.monotonic() > deadline:
            raise RuntimeError('Verified high-resolution source is not ready; cameras are saved. Resume after source preparation.')
        if time.monotonic() - last_message > 20:
            print('[photo-source] Waiting for the verified 4K clip/frame preparation; camera solution is preserved', flush=True)
            last_message = time.monotonic()
        time.sleep(2)
    if options.get('upgradeFrames'):
        source = Path(options['upgradeFrames'])
        meta_path = root / 'transforms.json'
        meta = json.loads(meta_path.read_text())
        if not meta.get('source_resolution_upgrade'):
            plan_path = root / 'source-upgrade-plan.json'
            before = root / 'transforms.before-source-upgrade.json'
            if plan_path.exists():
                meta = json.loads(before.read_text())
                plan = json.loads(plan_path.read_text())
                original_size, new_size, scores = plan['originalSize'], plan['size'], plan['alignmentPSNR']
            else:
                frames = meta['frames']
                original_size = image_size(root / frames[0]['file_path'])
                new_size = image_size(source / Path(frames[0]['file_path']).name)
                for frame in frames:
                    candidate = source / Path(frame['file_path']).name
                    if not candidate.is_file() or image_size(candidate) != new_size:
                        raise ValueError(f'Missing or inconsistent high-resolution frame: {candidate.name}')
                scores = []
                for index in np.linspace(0, len(frames) - 1, min(9, len(frames)), dtype=int):
                    frame = frames[index]
                    old = cv2.imread(str(root / frame['file_path']))
                    new = cv2.imread(str(source / Path(frame['file_path']).name))
                    new = cv2.resize(new, (old.shape[1], old.shape[0]), interpolation=cv2.INTER_AREA)
                    mse = float(np.mean((old.astype(float) - new.astype(float)) ** 2))
                    scores.append(float(10 * np.log10(255 ** 2 / max(mse, 1e-8))))
                if min(scores) < 20:
                    raise ValueError(f'High-resolution frames do not align with the reconstructed source cameras: {scores}')
                if new_size[0] <= original_size[0] or abs(new_size[0] / original_size[0] - new_size[1] / original_size[1]) > 1e-6:
                    raise ValueError('High-resolution frames must preserve the crop/aspect ratio')
                before.write_text(json.dumps(meta, indent=1))
                plan_path.write_text(json.dumps(dict(originalSize=original_size, size=new_size, alignmentPSNR=scores)))
            sx, sy = new_size[0] / original_size[0], new_size[1] / original_size[1]
            if sx <= 1 or abs(sx - sy) > 1e-6:
                raise ValueError('High-resolution frames must increase resolution without changing the crop/aspect ratio')
            frames = meta['frames']
            meta.pop('motion_mask_report', None)
            for frame in frames:
                target = root / frame['file_path']
                replacement = source / target.name
                temporary_link = target.with_name('.' + target.name + '.upgrade')
                temporary_link.unlink(missing_ok=True)
                os.link(replacement, temporary_link)
                temporary_link.replace(target)
                temporary_link.unlink(missing_ok=True)
                frame.pop('mask_path', None)
                for key, factor in [('w', sx), ('h', sy), ('fl_x', sx), ('fl_y', sy), ('cx', sx), ('cy', sy)]:
                    if key in frame:
                        frame[key] = int(round(frame[key] * factor)) if key in ('w', 'h') else frame[key] * factor
            for key, factor in [('w', sx), ('h', sy), ('fl_x', sx), ('fl_y', sy), ('cx', sx), ('cy', sy)]:
                if key in meta:
                    meta[key] = int(round(meta[key] * factor)) if key in ('w', 'h') else meta[key] * factor
            meta['source_resolution_upgrade'] = dict(originalSize=original_size, size=new_size,
                source=options.get('sourceVideo'), intervalSeconds=options.get('sourceInterval'), alignmentPSNR=scores,
                intrinsicsScale=[sx, sy], posesUnchanged=True)
            temporary = meta_path.with_suffix('.upgrade.tmp')
            temporary.write_text(json.dumps(meta, indent=1));temporary.replace(meta_path)
            plan_path.unlink(missing_ok=True)
            print('[photo-source] Installed matched native-resolution frames ' + json.dumps(meta['source_resolution_upgrade']), flush=True)
    if options.get('motionMasks'):
        from .motion_masks import build_masks
        build_masks(root)
    return options
