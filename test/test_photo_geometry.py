from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server.pipeline import photo_coverage, PipelineError, motion_window_bounds, stage_sharpness
from scripts.recover_colmap import reprojection_stats, trajectory_stats

class GeometryQualityTest(unittest.TestCase):
    def test_cached_duplicate_selection_cannot_silently_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);clean=root/'frames_clean';clean.mkdir();(clean/'img_00000.jpg').touch()
            (root/'selected_frames.json').write_text(json.dumps([{'source':'same.jpg'},{'source':'same.jpg'}]))
            with self.assertRaisesRegex(PipelineError,'repeated source images'):
                stage_sharpness('/unused',str(clean),1000,8,None)

    def test_fast_pan_does_not_duplicate_selected_sources(self):
        motion = [0.] * 1125
        motion[600] = 1000.
        bounds = motion_window_bounds(motion, 1000)
        self.assertEqual(len(bounds), 1001)
        self.assertTrue(all(a < b for a, b in zip(bounds, bounds[1:])))
        self.assertEqual((bounds[0], bounds[-1]), (0, 1125))
        selected = [max(range(a,b)) for a,b in zip(bounds,bounds[1:])]
        self.assertEqual(len(set(selected)),1000)

    def test_low_reprojection_cannot_hide_trajectory_jump(self):
        images = {i: SimpleNamespace(name=f'img_{i:05d}.jpg', qvec=np.array([1.,0,0,0]),
                                    tvec=-np.array([i * .01,0.,0.])) for i in range(100)}
        with patch('scripts.recover_colmap.read_images_binary',return_value=images):
            self.assertLess(trajectory_stats(Path('/unused'))['maximumNearbyStepRadius'], .03)
            images[50].tvec = np.array([10.,0.,0.])
            with self.assertRaisesRegex(RuntimeError,'trajectory discontinuity'):
                trajectory_stats(Path('/unused'))

    def test_partial_photographic_coverage_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);clean=root/'images';data=root/'data';clean.mkdir();data.mkdir()
            for i in range(10):(clean/f'{i}.jpg').touch()
            (data/'transforms.json').write_text(json.dumps({'frames':[{}]*4}))
            with self.assertRaisesRegex(PipelineError,'partial scene'):photo_coverage(str(clean),str(data))
            (data/'transforms.json').write_text(json.dumps({'frames':[{}]*9}))
            self.assertEqual(photo_coverage(str(clean),str(data)),(9,10))

    def test_camera_count_alone_does_not_pass_bad_geometry(self):
        camera=SimpleNamespace(model='SIMPLE_RADIAL',params=np.array([100,50,50,0.]))
        image=SimpleNamespace(qvec=np.array([1,0,0,0.]),tvec=np.zeros(3),camera_id=1,xys=np.array([[50.,50.]]))
        point=SimpleNamespace(xyz=np.array([0,0,5.]),image_ids=[1],point2D_idxs=[0])
        with patch('scripts.recover_colmap.read_cameras_binary',return_value={1:camera}),patch('scripts.recover_colmap.read_images_binary',return_value={1:image}),patch('scripts.recover_colmap.read_points3D_binary',return_value={1:point}):
            self.assertEqual(reprojection_stats(Path('/unused'))['medianPixels'],0)
            image.xys=np.array([[60.,50.]])
            with self.assertRaisesRegex(RuntimeError,'reprojection audit'):reprojection_stats(Path('/unused'))
