"""Regression: photographic export must retain radiance, not apply indoor pruning."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_space import build_photo_scene
from gsio import Gaussians, save_gaussians_ply, load_gaussians


class PhotoExportTest(unittest.TestCase):
    def test_capture_views_use_chronology_and_calibrated_fov(self):
        from PIL import Image
        g = Gaussians(np.array([[0.,0,0],[1.,1,1]]), np.full((2,3),.01),
                      np.tile([1,0,0,0],(2,1)), np.ones(2), np.ones((2,3)), None)
        positions=np.array([[3.,1,0],[1.,1,0],[2.,1,0]])
        cameras=(positions,np.tile([0.,1,0],(3,1)),np.tile([0.,0,-1],(3,1)))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); out=root/'scene';out.mkdir();data=root/'processed';data.mkdir()
            frames=[]
            for index in (3,1,2):
                name=f'frame_{index:05d}.jpg';Image.new('RGB',(16,8)).save(data/name)
                frames.append(dict(file_path=name))
            (data/'transforms.json').write_text(json.dumps(dict(h=1080,fl_y=1176.,frames=frames)))
            source=root/'source.ply';save_gaussians_ply(source,g)
            args=argparse.Namespace(up=None,scale=None,processed=str(data),splat=str(source),out=str(out),name='Calibrated')
            build_photo_scene(args,g,cameras)
            manifest=json.loads((out/'scene.json').read_text()); M=np.asarray(manifest['splatTransform'])
            self.assertEqual([f['sourceFrame'] for f in manifest['captureViews']],
                             [f'frame_{i:05d}.jpg' for i in (1,2,3)])
            self.assertAlmostEqual(manifest['fov'],np.degrees(2*np.arctan(1080/(2*1176.))))
            np.testing.assert_allclose(manifest['initialView']['position'], M[:3,:3]@positions[2]+M[:3,3])

    def test_preserves_all_gaussians_sh_and_unclipped_dc(self):
        rng = np.random.default_rng(2)
        n = 40
        means = rng.normal(size=(n, 3)).astype(np.float32)
        means[0, 1] = -100  # neither a floor nor an outlying background is a reason to delete radiance
        g = Gaussians(means, np.full((n, 3), .01), np.tile([1, 0, 0, 0], (n, 1)),
                      np.linspace(.002, .99, n), np.full((n, 3), 1.3), rng.normal(size=(n, 45)))
        cameras = (np.array([[2, 1, 3], [3, 2, 4], [4, 1, 5]]), np.tile([0, 0, 1.], (3, 1)),
                   np.tile([0, -1., 0], (3, 1)))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, out = root / "trained.ply", root / "scene"
            out.mkdir()
            save_gaussians_ply(source, g)
            a = argparse.Namespace(up=None, scale=None, processed=None, splat=str(source), out=str(out), name="Outdoor photo")
            build_photo_scene(a, g, cameras)
            self.assertEqual(source.read_bytes(), (out / "scene.ply").read_bytes())
            result = load_gaussians(out / "scene.ply")
            self.assertEqual(len(result), n)
            np.testing.assert_allclose(result.rgb, g.rgb, atol=1e-6)
            np.testing.assert_allclose(result.sh_rest, g.sh_rest, atol=1e-6)
            manifest = json.loads((out / "scene.json").read_text())
            self.assertEqual(manifest["units"], "reconstruction")
            self.assertEqual(manifest["viewMode"], "orbit")
            self.assertFalse(manifest["pipeline"]["visualPruning"])
            M = np.asarray(manifest["splatTransform"])
            s = np.cbrt(np.linalg.det(M[:3, :3]))
            R = M[:3, :3] / s
            np.testing.assert_allclose(R @ cameras[1][0], [0, 1, 0], atol=1e-9)
            np.testing.assert_allclose(manifest["initialView"]["position"], M[:3, :3] @ cameras[0][0] + M[:3, 3])


if __name__ == "__main__":
    unittest.main()
