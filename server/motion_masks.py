"""Conservative CPU motion masks from camera geometry and consistent optical flow.

Static statues are not classed as people: only confident motion that violates
static-scene epipolar geometry is excluded. Unsupported/ambiguous pixels stay valid.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def motion_outliers(flow, reverse, fundamental, threshold=2.5):
    h, w = flow.shape[:2]
    if np.linalg.norm(fundamental) < 1e-12:
        return np.zeros((h, w), bool)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    mx, my = xx + flow[..., 0], yy + flow[..., 1]
    back = cv2.remap(reverse, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    confidence = (np.linalg.norm(flow + back, axis=2) < 1.25) & (mx >= 1) & (mx < w - 1) & (my >= 1) & (my < h - 1)
    points = np.stack([xx, yy, np.ones_like(xx)], -1)
    lines = points @ fundamental.T
    distance = np.abs(lines[..., 0] * mx + lines[..., 1] * my + lines[..., 2]) / np.maximum(np.linalg.norm(lines[..., :2], axis=2), 1e-8)
    return confidence & (distance > threshold) & (np.linalg.norm(flow, axis=2) > 1)


def build_masks(data_dir, max_side=480):
    root = Path(data_dir)
    meta_path = root / 'transforms.json'
    meta = json.loads(meta_path.read_text())
    if meta.get('motion_mask_report') and all((root / f.get('mask_path', '')).is_file() for f in meta['frames']):
        return meta['motion_mask_report']
    frames = sorted(meta['frames'], key=lambda f: f['file_path'])
    images, sizes, intrinsics, poses = [], [], [], []
    cv2.setNumThreads(2)
    for frame in frames:
        image = cv2.imread(str(root / frame['file_path']), cv2.IMREAD_GRAYSCALE)
        h, w = image.shape
        ratio = min(1, max_side / w)
        size = (round(w * ratio), round(h * ratio))
        images.append(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
        sizes.append((w, h))
        get = lambda key: frame.get(key, meta.get(key))
        K = np.array([[get('fl_x'), 0, get('cx')], [0, get('fl_y'), get('cy')], [0, 0, 1]], float)
        K[:2] *= ratio
        intrinsics.append(K)
        poses.append(np.asarray(frame['transform_matrix'], float) @ np.diag([1, -1, -1, 1]))
    masks = [np.zeros(image.shape, bool) for image in images]
    detector = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    print(f'[motion] Checking {len(frames)} frames against static-scene camera geometry (CPU)', flush=True)
    for i in range(len(frames) - 1):
        relative = np.linalg.inv(poses[i + 1]) @ poses[i]
        t = relative[:3, 3]
        skew = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        F = np.linalg.inv(intrinsics[i + 1]).T @ skew @ relative[:3, :3] @ np.linalg.inv(intrinsics[i])
        if np.linalg.norm(F) < 1e-12 or images[i].shape != images[i + 1].shape:
            continue
        forward = detector.calc(images[i], images[i + 1], None)
        reverse = detector.calc(images[i + 1], images[i], None)
        masks[i] |= motion_outliers(forward, reverse, F)
        masks[i + 1] |= motion_outliers(reverse, forward, F.T)
        if (i + 1) % 100 == 0:
            print(f'[motion] {i + 1}/{len(frames)} frame pairs checked', flush=True)
    folder = root / 'motion-masks'
    folder.mkdir(exist_ok=True)
    fractions, skipped = [], 0
    preview = Image.new('RGB', (3 * 480, 3 * 295), '#15181d')
    picks = {int(index): p for p, index in enumerate(np.linspace(0, len(frames) - 1, 9))}
    for i, frame in enumerate(frames):
        moving = cv2.dilate(masks[i].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if moving.mean() > .15:
            moving[:] = False  # widespread disagreement is not a reliable foreground mask
            skipped += 1
        fractions.append(float(moving.mean()))
        path = folder / (Path(frame['file_path']).stem + '.png')
        valid = cv2.resize((~moving).astype(np.uint8) * 255, sizes[i], interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(path), valid)
        frame['mask_path'] = str(path.relative_to(root))
        if i in picks:
            image = Image.open(root / frame['file_path']).convert('RGB').resize((images[i].shape[1], images[i].shape[0]))
            pixels = np.asarray(image).copy()
            pixels[moving] = (pixels[moving] * .35 + np.array([255, 0, 0]) * .65).astype(np.uint8)
            position = picks[i]; x, y = (position % 3) * 480, (position // 3) * 295
            preview.paste(Image.fromarray(pixels), (x, y))
            ImageDraw.Draw(preview).text((x + 6, y + 274), f'Excluded motion: {100 * fractions[-1]:.2f}%', fill='white')
    report = dict(method='forward/backward-consistent epipolar motion; no semantic person/statue classification',
                  frames=len(frames), medianMaskedFraction=float(np.median(fractions)), maxMaskedFraction=max(fractions),
                  ambiguousFramesKeptUnmasked=skipped, maxAllowedFraction=.15, detectionWidth=max_side)
    meta['motion_mask_report'] = report
    temporary = meta_path.with_suffix('.motion.tmp')
    temporary.write_text(json.dumps(meta, indent=1)); temporary.replace(meta_path)
    (root.parent / 'preview').mkdir(exist_ok=True)
    preview.save(root.parent / 'preview/motion-masks.jpg', quality=90)
    (folder / 'report.json').write_text(json.dumps(report, indent=2))
    print('[motion] ' + json.dumps(report), flush=True)
    return report
