"""Image caching must retain pixels/intrinsics without calling CUDA host pinning."""
from pathlib import Path
import sys
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanager
from server.photo_data import PhotoDataManager
from server.photo_data import PhotoDataManagerConfig
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from PIL import Image


class Dataset:
    def __init__(self):
        self.cameras = Cameras(camera_to_worlds=torch.eye(4)[:3].repeat(3, 1, 1),
                               fx=torch.full((3, 1), 10.), fy=torch.full((3, 1), 10.),
                               cx=torch.full((3, 1), 8.), cy=torch.full((3, 1), 6.),
                               width=torch.full((3, 1), 16), height=torch.full((3, 1), 12),
                               distortion_params=torch.zeros(3, 6))

    def __len__(self):
        return 3

    def get_data(self, idx, image_type):
        image = torch.arange(12 * 16 * 3).to(torch.uint8).reshape(12, 16, 3) if getattr(self, "pattern", False) else torch.full((12, 16, 3), idx, dtype=torch.uint8)
        return {"image": image}


class CacheTest(unittest.TestCase):
    def test_nonzero_distortion_matches_native_pixels_and_intrinsics(self):
        managers = []
        for cls in (FullImageDatamanager, PhotoDataManager):
            manager = cls.__new__(cls)
            torch.nn.Module.__init__(manager)
            manager.config = SimpleNamespace(cache_images_type="uint8")
            manager.train_dataset = Dataset()
            manager.train_dataset.pattern = True
            manager.train_dataset.cameras.distortion_params[:, 0] = 0.02
            managers.append(manager)
        with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
            native = managers[0]._load_images("train", "cpu")
        actual = managers[1]._load_images("train", "cpu")
        for first, second in zip(native, actual):
            torch.testing.assert_close(first["image"], second["image"], rtol=0, atol=0)
        for key in ("fx", "fy", "cx", "cy", "width", "height"):
            torch.testing.assert_close(getattr(managers[0].train_cameras, key), getattr(managers[1].train_cameras, key))

    def test_manager_prepares_both_splits_before_training_without_pinning(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            frames = []
            for i in range(10):
                Image.new("RGB", (4, 4), (i, i, i)).save(root / f"{i}.png")
                pose = torch.eye(4)
                pose[0, 3] = i
                frames.append({"file_path": f"{i}.png", "transform_matrix": pose.tolist()})
            (root / "transforms.json").write_text(json.dumps({"w": 4, "h": 4, "fl_x": 3., "fl_y": 3.,
                "cx": 2., "cy": 2., "camera_model": "OPENCV", "frames": frames}))
            config = PhotoDataManagerConfig(cache_images="cpu", cache_images_type="uint8",
                dataparser=NerfstudioDataParserConfig(data=root, load_3D_points=False, downscale_factor=1,
                    orientation_method="none", center_method="none", auto_scale_poses=False))
            with patch.object(torch.Tensor, "pin_memory", side_effect=AssertionError("must not pin")):
                manager = config.setup(device="cpu", test_mode="val")
            self.assertEqual(len(manager.cached_train), 9)
            self.assertEqual(len(manager.cached_eval), 1)

    def test_cache_is_unpinned_and_preserves_images(self):
        manager = PhotoDataManager.__new__(PhotoDataManager)
        torch.nn.Module.__init__(manager)
        manager.config = SimpleNamespace(cache_images_type="uint8")
        manager.train_dataset = Dataset()
        manager.eval_dataset = Dataset()
        with patch.object(torch.Tensor, "pin_memory", side_effect=AssertionError("must not pin")):
            for split in ("train", "eval"):
                images = manager._load_images(split, "cpu")
                self.assertEqual(len(images), 3)
                for i, data in enumerate(images):
                    self.assertEqual(data["image"].shape, (12, 16, 3))
                    self.assertTrue(bool((data["image"] == i).all()))
                    self.assertFalse(data["image"].is_pinned())
        torch.testing.assert_close(manager.train_cameras.fx, torch.full((3, 1), 10.))


if __name__ == "__main__":
    unittest.main()
