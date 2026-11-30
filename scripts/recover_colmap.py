"""Server-invoked recovery of overlapping COLMAP fragments, followed by global BA."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import statistics
import sqlite3
import re
import numpy as np

from nerfstudio.data.utils.colmap_parsing_utils import read_images_binary, read_cameras_binary, read_points3D_binary, qvec2rotmat


def image_ids(path):
    file = Path(path) / 'images.bin'
    return set(read_images_binary(file)) if file.exists() else set()


def trajectory_stats(path, maximum_step=.2):
    """Reject gross discontinuities between nearby, chronologically named frames.

    Reprojection alone cannot catch independently scaled portions of a walk.
    Missing stretches are excluded rather than interpreted as single steps.
    """
    images = sorted(read_images_binary(Path(path) / 'images.bin').values(), key=lambda image: image.name)
    centers = np.array([-qvec2rotmat(image.qvec).T @ image.tvec for image in images])
    radius = float(np.percentile(np.linalg.norm(centers - np.median(centers, axis=0), axis=1), 90))
    indices = [int(re.findall(r'\d+', image.name)[-1]) for image in images]
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1) / max(radius, 1e-8)
    near = [(i, float(step)) for i, step in enumerate(steps) if 0 < indices[i+1] - indices[i] <= 5]
    worst = max(near, key=lambda pair: pair[1], default=(0, 0.))
    result = dict(maximumNearbyStepRadius=worst[1], checkedPairs=len(near), radius=radius,
                  fromImage=images[worst[0]].name, toImage=images[min(worst[0]+1, len(images)-1)].name)
    if worst[1] > maximum_step:
        raise RuntimeError('Camera trajectory discontinuity: ' + json.dumps(result))
    return result


def repair_saved_model(a, plan):
    """Reconnect a saved solve using a broadly overlapping coherent fragment.

    The plan is local operator provenance, never an unauthenticated API input.
    COLMAP estimates the alignment from shared observations; no positions are
    interpolated across the broken segment.
    """
    a.work.mkdir(parents=True, exist_ok=True)
    seed = Path(plan['seed']); bridge = Path(plan['bridge'])
    clipped = a.work / 'clipped'; merged = a.work / 'reconnected'; unique = a.work / 'unique'
    for folder in (clipped, merged, unique, a.out):
        folder.mkdir(parents=True, exist_ok=True)
    def remove(source, target, names, label):
        listing = a.work / (label + '.txt')
        listing.write_text('\n'.join(names) + '\n')
        subprocess.run(['colmap', 'image_deleter', '--input_path', str(source), '--output_path', str(target),
                        '--image_names_path', str(listing)], check=True)
    images = read_images_binary(seed / 'images.bin')
    cut = [image.name for image in images.values() if image.name >= plan['replaceFrom']]
    print(f'[recover] Reconnecting discontinuity: retain {len(images)-len(cut)} seed cameras and align overlapping fragment', flush=True)
    remove(seed, clipped, cut, 'replace-segment')
    subprocess.run(['colmap', 'model_merger', '--input_path1', str(clipped), '--input_path2', str(bridge),
                    '--output_path', str(merged), '--max_reproj_error', '4'], check=True)
    remove(merged, unique, plan['duplicateImages'], 'duplicate-images')
    count = len(image_ids(unique))
    if count < a.expected * a.minimum:
        raise RuntimeError(f'Reconnected model has only {count}/{a.expected} unique cameras')
    before = trajectory_stats(unique)
    print('[recover] Reconnected trajectory ' + json.dumps(before), flush=True)
    # Fragment merging can retain a camera while discarding most of its tracks.
    # Rebuild tracks from the cached match graph before allowing BA to move it.
    triangulated = a.work / 'retriangulated'
    triangulated.mkdir(exist_ok=True)
    database = a.database or a.out.parents[1] / 'database.db'
    images_dir = a.images or a.out.parents[3] / 'frames_clean'
    print('[recover] Rebuilding shared tracks for reconnected unique camera views', flush=True)
    subprocess.run(['colmap', 'point_triangulator', '--database_path', str(database), '--image_path', str(images_dir),
                    '--input_path', str(unique), '--output_path', str(triangulated), '--clear_points', '1',
                    '--refine_intrinsics', '0', '--Mapper.num_threads', '12', '--Mapper.ba_use_gpu', '0',
                    '--Mapper.tri_ignore_two_view_tracks', '0', '--Mapper.tri_min_angle', '.5'], check=True)
    track_counts = [int((image.point3D_ids >= 0).sum()) for image in
                    read_images_binary(triangulated / 'images.bin').values()]
    unsupported = sum(count < 30 for count in track_counts)
    print(f'[recover] Triangulated support: median {np.median(track_counts):.0f} tracks/view; {unsupported} views below 30 tracks', flush=True)
    if unsupported > max(2, a.expected * .02):
        raise RuntimeError(f'{unsupported} recovered cameras have insufficient triangulated support; refusing unconstrained BA/training')
    subprocess.run(['colmap', 'bundle_adjuster', '--input_path', str(triangulated), '--output_path', str(a.out),
                    '--BundleAdjustmentCeres.max_num_iterations', '50', '--BundleAdjustmentCeres.use_gpu', '0'], check=True)
    report = dict(expected=a.expected, recovered=len(image_ids(a.out)),
                  removedDuplicateImages=len(plan['duplicateImages']), repairPlan=plan,
                  reprojectionAudit=reprojection_stats(a.out), trajectoryAudit=trajectory_stats(a.out))
    (a.work / 'recovery.json').write_text(json.dumps(report, indent=2))
    print('[recover] complete ' + json.dumps(report), flush=True)


def reprojection_stats(path):
    cameras = read_cameras_binary(path / 'cameras.bin')
    images = read_images_binary(path / 'images.bin')
    points = read_points3D_binary(path / 'points3D.bin')
    transforms = {key: (qvec2rotmat(image.qvec), image.tvec) for key, image in images.items()}
    errors, behind = [], 0
    for point in list(points.values())[::max(1, len(points) // 5000)]:
        for image_id, index in list(zip(point.image_ids, point.point2D_idxs))[:8]:
            image = images[image_id]; camera = cameras[image.camera_id]
            rotation, translation = transforms[image_id]
            xyz = rotation @ point.xyz + translation
            if xyz[2] <= 0:
                behind += 1
                continue
            xy = xyz[:2] / xyz[2]
            params = camera.params
            if camera.model == 'SIMPLE_RADIAL':
                xy *= 1 + params[3] * np.dot(xy, xy)
                pixel = xy * params[0] + params[1:3]
            elif camera.model == 'PINHOLE':
                pixel = xy * params[:2] + params[2:4]
            else:
                raise RuntimeError(f'Recovery audit does not support {camera.model}')
            errors.append(float(np.linalg.norm(pixel - image.xys[index])))
    if not errors:
        raise RuntimeError('No usable triangulated observations after recovery')
    result = dict(medianPixels=float(np.median(errors)), p90Pixels=float(np.percentile(errors, 90)),
                  behindCameraFraction=behind / (len(errors) + behind), observations=len(errors))
    if result['medianPixels'] > 2 or result['p90Pixels'] > 6 or result['behindCameraFraction'] > .01:
        raise RuntimeError('Recovered geometry failed its reprojection audit: ' + json.dumps(result))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--expected', type=int, required=True)
    p.add_argument('--minimum', type=float, default=.9)
    p.add_argument('--database', type=Path)
    p.add_argument('--images', type=Path)
    a = p.parse_args()
    plan = a.work.parent / 'repair-plan.json'
    if plan.exists():
        repair_saved_model(a, json.loads(plan.read_text()))
        return
    models = {folder: image_ids(folder) for folder in a.source.iterdir() if folder.is_dir()}
    models = {folder: ids for folder, ids in models.items() if ids}
    if not models:
        raise RuntimeError('No saved camera fragments found')
    # Tiny degenerate fragments can invent extreme focal lengths/distortion.
    # Do not use those false matches as a bridge between otherwise sound models.
    calibration = {folder: list(read_cameras_binary(folder / 'cameras.bin').values())[0]
                   for folder in models}
    reference = statistics.median([camera.params[0] / camera.width for folder, camera in calibration.items()
                                   if len(models[folder]) >= 50] or
                                  [camera.params[0] / camera.width for camera in calibration.values()])
    invalid = [folder for folder, camera in calibration.items()
               if not .75 < (camera.params[0] / camera.width) / reference < 1.25
               or (camera.model == 'SIMPLE_RADIAL' and abs(camera.params[3]) > .3)]
    for folder in invalid:
        print(f'[recover] Rejecting degenerate calibration in fragment {folder.name}', flush=True)
        models.pop(folder)
    a.work.mkdir(parents=True, exist_ok=True)
    best = max(models, key=lambda f: len(models[f]))
    attempts, rejected, merges = 0, set(), []
    print(f'[recover] Seed: {len(models[best])}/{a.expected} cameras; aligning all overlapping fragments hierarchically', flush=True)
    while True:
        # Build companion clusters too: a fragment may have only a short overlap
        # with the main model but a strong bridge through another fragment.
        contained = [folder for folder, ids in models.items() if any(
            folder != other and ids <= other_ids and (len(ids) < len(other_ids) or str(folder) > str(other))
            for other, other_ids in models.items())]
        for folder in contained:
            models.pop(folder)
        choices = [(len(left_ids & right_ids), len(left_ids | right_ids), left, right)
                   for left, left_ids in models.items() for right, right_ids in models.items()
                   if str(left) < str(right) and len(left_ids & right_ids) >= 3
                   and (str(left), str(right)) not in rejected]
        if not choices:
            break
        overlap, _, left, right = max(choices, key=lambda row: (row[0], row[1]))
        if len(models[left]) < len(models[right]):
            left, right = right, left
        attempts += 1
        output = a.work / f'merge-{attempts:02d}'
        if output.exists():
            shutil.rmtree(output)
        output.mkdir()
        previous_count = max(len(models[left]), len(models[right]))
        print(f'[recover] Aligning {left.name} + {right.name}: {overlap} shared cameras', flush=True)
        for tolerance in (4, 8, 16, 32, 64):
            command = ['colmap', 'model_merger', '--input_path1', str(left), '--input_path2', str(right),
                       '--output_path', str(output), '--max_reproj_error', str(tolerance)]
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (a.work / f'merge-{attempts:02d}-{tolerance}.log').write_text(result.stdout)
            merged_ids = image_ids(output)
            if not result.returncode and len(merged_ids) > previous_count:
                break
        if result.returncode or len(merged_ids) <= previous_count:
            print(f'[recover] Alignment did not pass; retaining both fragments', flush=True)
            rejected.add(tuple(sorted((str(left), str(right)))))
            continue
        merges.append(dict(left=left.name, right=right.name, overlap=overlap,
                           cameras=len(merged_ids), initialTolerance=tolerance))
        models.pop(left); models.pop(right); models[output] = merged_ids
        largest = max(map(len, models.values()))
        print(f'[recover] merged {largest}/{a.expected} cameras; latest aligned cluster has {len(merged_ids)}', flush=True)
    current = max(models, key=lambda folder: len(models[folder]))
    ids = models[current]
    used_global = False
    if len(ids) < a.expected * a.minimum:
        database = a.database or a.out.parents[1] / 'database.db'
        images = a.images or a.source.parents[2] / 'frames_clean'
        # Bootstrap the global solver with the well-constrained large model's
        # calibration, rather than the database's generic default focal length.
        # Only this recovery job's private database copy is modified.
        cameras = read_cameras_binary(best / 'cameras.bin')
        with sqlite3.connect(database) as connection:
            for camera in cameras.values():
                connection.execute('UPDATE cameras SET params=?, prior_focal_length=1 WHERE camera_id=?',
                                   (camera.params.astype(np.float64).tobytes(), camera.id))
        global_output = a.work / 'global'
        if global_output.exists():
            shutil.rmtree(global_output)
        global_output.mkdir()
        print(f'[recover] Fragment alignment reached {len(ids)}/{a.expected}. Solving the complete cached match graph with calibrated intrinsics', flush=True)
        subprocess.run(['colmap', 'global_mapper', '--database_path', str(database), '--image_path', str(images),
                        '--output_path', str(global_output), '--GlobalMapper.num_threads', '12',
                        '--GlobalMapper.gp_use_gpu', '0', '--GlobalMapper.ba_ceres_use_gpu', '0',
                        '--GlobalMapper.ba_refine_focal_length', '0', '--GlobalMapper.ba_refine_extra_params', '0',
                        '--GlobalMapper.keep_max_num_tracks', '500000', '--GlobalMapper.ba_ceres_max_num_iterations', '60',
                        '--GlobalMapper.tri_complete_max_reproj_error', '4', '--GlobalMapper.tri_merge_max_reproj_error', '4'], check=True)
        global_models = {folder: image_ids(folder) for folder in global_output.iterdir() if folder.is_dir()}
        if global_models:
            candidate = max(global_models, key=lambda folder: len(global_models[folder]))
            if len(global_models[candidate]) > len(ids):
                current, ids, used_global = candidate, global_models[candidate], True
                print(f'[recover] Global solve registered {len(ids)}/{a.expected} cameras', flush=True)
    if len(ids) < a.expected * a.minimum:
        raise RuntimeError(f'Camera recovery reached only {len(ids)}/{a.expected}; refusing to train an incomplete scene')
    a.out.mkdir(parents=True, exist_ok=True)
    print(f'[recover] Refining all {len(ids)} cameras and their shared geometry with global bundle adjustment', flush=True)
    subprocess.run(['colmap', 'bundle_adjuster', '--input_path', str(current), '--output_path', str(a.out),
                    '--BundleAdjustmentCeres.max_num_iterations', '50', '--BundleAdjustmentCeres.use_gpu', '0'], check=True)
    subprocess.run(['colmap', 'model_analyzer', '--path', str(a.out)], check=True)
    audit = reprojection_stats(a.out)
    trajectory = trajectory_stats(a.out)
    print('[recover] Geometry audit ' + json.dumps(audit), flush=True)
    report = dict(seed=best.name, expected=a.expected, recovered=len(image_ids(a.out)), merges=merges,
                  rejectedFragments=[f.name for f in models if models[f] - ids], maxInitialMergeTolerance=64,
                  degenerateCalibrationFragments=[f.name for f in invalid],
                  globalBundleAdjustment=True, calibratedGlobalSolve=used_global, reprojectionAudit=audit,
                  trajectoryAudit=trajectory)
    (a.work / 'recovery.json').write_text(json.dumps(report, indent=2))
    print('[recover] complete ' + json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
