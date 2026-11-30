"""CPU image cache without CUDA host-memory pinning for the Thor photo trainer."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Type

import torch
from nerfstudio.data.datamanagers.full_images_datamanager import (
    FullImageDatamanager, FullImageDatamanagerConfig, _undistort_image,
)
from nerfstudio.data.datasets.base_dataset import InputDataset


@dataclass
class PhotoDataManagerConfig(FullImageDatamanagerConfig):
    _target: Type = field(default_factory=lambda: PhotoDataManager)


class PhotoDataManager(FullImageDatamanager[InputDataset]):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.test_mode != "inference":
            # Finish CPU preprocessing before CUDA training/optimization starts.
            # Later evaluation must not register a multi-GB pinned image cache.
            _ = self.cached_train
            _ = self.cached_eval

    def _load_images(self, split, cache_images_device):
        if cache_images_device != "cpu":
            raise ValueError("PhotoDataManager requires cache_images='cpu'")
        dataset = self.train_dataset if split == "train" else self.eval_dataset if split == "eval" else None
        if dataset is None:
            raise ValueError(f"Unknown image split: {split}")

        def undistort(idx):
            data = dataset.get_data(idx, image_type=self.config.cache_images_type)
            camera = dataset.cameras[idx].reshape(())
            assert data["image"].shape[:2] == (camera.height.item(), camera.width.item())
            if camera.distortion_params is None or torch.all(camera.distortion_params == 0):
                return data
            K, image, mask = _undistort_image(camera, camera.distortion_params.numpy(), data,
                                             data["image"].numpy(), camera.get_intrinsics_matrices().numpy())
            data["image"] = torch.from_numpy(image)
            if mask is not None:
                data["mask"] = mask
            dataset.cameras.fx[idx], dataset.cameras.fy[idx] = float(K[0, 0]), float(K[1, 1])
            dataset.cameras.cx[idx], dataset.cameras.cy[idx] = float(K[0, 2]), float(K[1, 2])
            dataset.cameras.width[idx], dataset.cameras.height[idx] = image.shape[1], image.shape[0]
            return data

        images = []
        print(f"[photo-cache] Preparing {len(dataset)} {split} images in ordinary CPU memory", flush=True)
        with ThreadPoolExecutor(max_workers=2) as executor:
            for i, data in enumerate(executor.map(undistort, range(len(dataset))), start=1):
                images.append(data)
                if i % 100 == 0 or i == len(dataset):
                    print(f"[photo-cache] {split}: {i}/{len(dataset)} images ready (unpinned)", flush=True)
        # Preserve upstream undistortion/intrinsics exactly; only host registration
        # changes. next_train/next_eval still transfer the selected image to CUDA.
        self.train_cameras = self.train_dataset.cameras
        return images
