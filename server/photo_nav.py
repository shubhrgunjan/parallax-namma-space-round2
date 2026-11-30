"""Conservative flat-ground walking proxy for uncalibrated photographic scenes."""
import base64
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.ndimage import binary_closing, binary_dilation, distance_transform_edt, label
from scipy.spatial import cKDTree


def prepare(scene_dir, out_dir, *, floor_height=None):
    scene_dir, out_dir = Path(scene_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((scene_dir / 'scene.json').read_text())
    vertex = PlyData.read(str(scene_dir / manifest['splat']))['vertex'].data
    points = np.column_stack([vertex[a] for a in 'xyz'])
    matrix = np.asarray(manifest['splatTransform'])
    points = points @ matrix[:3, :3].T + matrix[:3, 3]
    spawn = np.asarray(manifest['spawn']['position'])
    path = np.asarray(manifest['capturePath'])
    # Limit navigation to observed ground around the recorded camera trajectory.
    low, high = np.percentile(path, [1, 99], axis=0)
    low -= 3; high += 3
    cell = 0.12
    cols, rows = np.ceil((high - low) / cell).astype(int)
    xx, zz = np.meshgrid(low[0] + (np.arange(cols) + .5) * cell,
                         low[1] + (np.arange(rows) + .5) * cell)
    distance = cKDTree(path).query(np.column_stack([xx.ravel(), zz.ravel()]))[0].reshape(rows, cols)
    floor = floor_height
    if floor is None:
        local = (np.linalg.norm(points[:, [0, 2]] - spawn[[0, 2]], axis=1) < 5) & (vertex['opacity'] > 0)
        heights = points[local, 1]
        bins = np.arange(spawn[1] - 4, spawn[1] - .6, .12)
        hist, edges = np.histogram(heights, bins=bins)
        floor = float(edges[np.argmax(hist)] + .06)
    def cell_counts(xz):
        ij = np.floor((xz - low) / cell).astype(int)
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < cols) & (ij[:, 1] >= 0) & (ij[:, 1] < rows)
        counts = np.zeros((rows, cols), np.int32)
        np.add.at(counts, (ij[inside, 1], ij[inside, 0]), 1)
        return counts

    body = (points[:, 1] > floor + .4) & (points[:, 1] < spawn[1] + .2) & (vertex['opacity'] > 0)
    solid = binary_closing(cell_counts(points[body][:, [0, 2]]) >= 5, iterations=2)
    obstacles = binary_dilation(solid, iterations=2)
    observed = distance < 2.8
    if floor_height is not None:
        floor_points = (np.abs(points[:, 1] - floor) <= .14) & (vertex['opacity'] > -2.2)
        textured = cell_counts(points[floor_points][:, [0, 2]]) >= 2
        supported = binary_dilation(binary_closing(textured, iterations=3), iterations=2)
        observed &= supported | (distance < .55)
    free = observed & ~obstacles
    # Retain the component containing the closest safe spawn; don't teleport across walls.
    candidates = np.column_stack([xx[free], zz[free]])
    if not len(candidates):
        raise ValueError('No free navigation cells found')
    nearest = candidates[np.argmin(np.linalg.norm(candidates - spawn[[0, 2]], axis=1))]
    cx, cz = np.floor((nearest - low) / cell).astype(int)
    components, _ = label(free)
    free &= components == components[cz, cx]
    clearance = distance_transform_edt(free) * cell
    # Include the cell's half diagonal so every marked spawn fits the body.
    flags = free.astype(np.uint8) | ((free & (clearance >= .35)).astype(np.uint8) * 2)
    # Spawn in a WALK cell rather than the clearance margin.
    candidates = np.column_stack([xx[(flags & 2) != 0], zz[(flags & 2) != 0]])
    if not len(candidates):
        raise ValueError('No safe walking clearance found')
    nearest = candidates[np.argmin(np.linalg.norm(candidates - spawn[[0, 2]], axis=1))]
    nav = dict(version=1, cellSize=cell, originX=float(low[0]), originZ=float(low[1]),
               cols=int(cols), rows=int(rows), agentRadius=.25,
               data=base64.b64encode(flags.tobytes()).decode(), collisionChecked=False,
               collisionSource=('Approximate opaque Gaussian occupancy; registered floor evidence'
                                if floor_height is not None else
                                'Approximate opaque Gaussian occupancy; flat inferred ground'))
    view = manifest['initialView']
    direction = np.asarray(view['target']) - np.asarray(view['position'])
    manifest['spawn'] = dict(position=[float(nearest[0]), float(spawn[1]), float(nearest[1])],
                             yaw=float(np.arctan2(-direction[0], -direction[2])))
    manifest['viewMode'] = 'walk'
    manifest['navigationPhysics'] = dict(floorHeight=floor, characterRadius=.25,
                                         mode='flat-ground collision and wall sliding', approximate=True)
    manifest['quality']['warnings'] = ['Walking collisions and ground are inferred approximations; scale is uncalibrated.']
    (out_dir / 'nav.json').write_text(json.dumps(nav))
    (out_dir / 'scene.json').write_text(json.dumps(manifest))
    return dict(walkableCells=int(((flags & 2) != 0).sum()), floorHeight=floor,
                spawn=manifest['spawn'], approximate=True)
