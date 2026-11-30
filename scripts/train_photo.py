"""Server-invoked native photo trainer with capped growth and bounded periodic evaluation."""
import argparse
from copy import deepcopy
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nerfstudio.configs.method_configs import method_configs
from nerfstudio.scripts.train import main as train
from server.photo_model import PhotoSplatfactoModelConfig
from server.photo_data import PhotoDataManagerConfig
from server.photo_trainer import PhotoTrainerConfig
from server.photo_source import prepare_source
from server.photo_preview import preview_monitor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iters", type=int, default=35000)
    p.add_argument("--cap", type=int, default=3500000)
    p.add_argument("--densify", type=float, default=0.0005)
    p.add_argument("--stop-split", type=int, default=25000)
    p.add_argument("--cull-scale", type=float, default=0.3)
    p.add_argument("--scale-factor", type=float, default=1)
    p.add_argument("--downscale-factor", type=int, default=1)
    p.add_argument("--resolution-downscales", type=int,
                   help="Additional model downscales; defaults to full input size for short fresh runs")
    p.add_argument("--rasterize-mode", choices=("classic", "antialiased"))
    p.add_argument("--load-dir", type=Path)
    p.add_argument("--load-step", type=int)
    a = p.parse_args()
    if a.cap <= 0:
        p.error("--cap must be positive")
    if a.resolution_downscales is not None and a.resolution_downscales < 0:
        p.error("--resolution-downscales must be nonnegative")
    options = prepare_source(a.data) or {}
    config = deepcopy(method_configs["splatfacto-big"])
    trainer_values = vars(config).copy()
    trainer_values.pop("_target", None)
    config = PhotoTrainerConfig(**trainer_values)
    manager_values = vars(config.pipeline.datamanager).copy()
    manager_values.pop("_target", None)
    config.pipeline.datamanager = PhotoDataManagerConfig(**manager_values)
    config.pipeline.datamanager.cache_images = "cpu"
    # Source JPEGs are 8-bit. Keep that representation in the full-frame CPU
    # cache; upstream converts only the active training image to float on CUDA.
    # 817 native 4K float images alone would occupy roughly 76 GiB on Thor.
    config.pipeline.datamanager.cache_images_type = "uint8"
    values = vars(config.pipeline.model).copy()
    values.pop("_target", None)
    config.pipeline.model = PhotoSplatfactoModelConfig(**values, max_gaussians=a.cap)
    model = config.pipeline.model
    saved = a.load_dir.parent / "config.yml" if a.load_dir else None
    if a.resolution_downscales is not None:
        model.num_downscales = a.resolution_downscales
    elif a.load_dir is not None:
        if saved is not None and saved.is_file():
            value = re.search(r"^\s*num_downscales:\s*(\d+)\s*$", saved.read_text(), re.M)
            if value:
                model.num_downscales = int(value[1])
    elif a.iters <= 3200:
        # The stock schedule can leave a short run below input resolution
        # until after its final step.
        model.num_downscales = 0
    if a.rasterize_mode:
        model.rasterize_mode = a.rasterize_mode
    elif saved is not None and saved.is_file():
        rasterizer = re.search(r"^\s*rasterize_mode:\s*(classic|antialiased)\s*$", saved.read_text(), re.M)
        if rasterizer:
            model.rasterize_mode = rasterizer[1]
    model.densify_grad_thresh = a.densify
    config.pipeline.model.stop_split_at = a.stop_split
    config.pipeline.model.cull_scale_thresh = a.cull_scale
    if options.get("optimizeCameras"):
        config.pipeline.model.camera_optimizer.mode = "SO3xR3"
        print("[photo] Optimizing small camera pose corrections against static image regions", flush=True)
    config.data, config.output_dir = a.data, a.out
    config.max_num_iterations = a.iters
    config.steps_per_save = 1000
    config.steps_per_eval_batch = 0
    config.steps_per_eval_image = 1000
    config.steps_per_eval_all_images = 0  # eight held-out/training views are audited after export
    config.vis = "tensorboard"
    config.viewer.quit_on_train_completion = True
    config.pipeline.datamanager.dataparser.scale_factor = a.scale_factor
    config.pipeline.datamanager.dataparser.downscale_factor = a.downscale_factor
    config.load_dir, config.load_step = a.load_dir, a.load_step
    print(f"[photo] cap={a.cap:,}, densify={a.densify}, input downscale={a.downscale_factor}, "
          f"model downscales={model.num_downscales}; "
          "checkpoint every 1000, single-view eval every 1000, final multi-view audit", flush=True)
    with preview_monitor(a.out):
        train(config)


if __name__ == "__main__":
    main()
