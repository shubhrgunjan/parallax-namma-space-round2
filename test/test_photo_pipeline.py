"""Guard the preset handoff: refined settings must reach extraction and training."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import pipeline


class PhotoPipelineTest(unittest.TestCase):
    def test_export_uses_final_weights_instead_of_resume_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir = root / "run"
            models = run_dir / "nerfstudio_models"
            models.mkdir(parents=True)
            cfg = run_dir / "config.yml"
            cfg.write_text("load_step: 2000\nmax_num_iterations: 35000\n")
            (models / "step-000037000.ckpt").touch()
            def export(cmd, *args, **kwargs):
                export_cfg = Path(cmd[cmd.index("--load-config") + 1])
                self.assertIn("load_step: null", export_cfg.read_text())
                (root / "splat.ply").touch()
            with patch.object(pipeline, "_run", side_effect=export):
                pipeline.stage_export(str(root), str(root), Mock())
            self.assertIn("load_step: 2000", cfg.read_text())

    def test_interrupted_checkpoint_is_resumed_not_published_as_finished(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "transforms.json").write_text(json.dumps({"frames": [
                {"transform_matrix": np.eye(4).tolist()},
                {"transform_matrix": (np.eye(4) + np.array([[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])).tolist()},
            ]}))
            train = root / "training" / "run"
            models = train / "nerfstudio_models"
            models.mkdir(parents=True)
            (train / "config.yml").write_text("max_num_iterations: 35000\n")
            (models / "step-000001999.ckpt").touch()
            newer = root / "training" / "zzz-failed-startup"
            newer.mkdir()
            (newer / "config.yml").write_text("max_num_iterations: 35000\n")
            with patch.object(pipeline, "_run") as run:
                pipeline.stage_train(str(root), str(root / "training"), "refined", Mock())
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--load-step") + 1], "1999")
            self.assertEqual(cmd[cmd.index("--load-dir") + 1], str(models))

    def test_colmap_path_honours_sampling_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = root / "capture.mp4"
            video.touch()
            names = ["stage_frames", "stage_sharpness", "stage_poses", "stage_train", "stage_export", "stage_space"]
            mocks = {}
            from contextlib import ExitStack
            with ExitStack() as stack:
                for name in names:
                    mocks[name] = stack.enter_context(patch.object(pipeline, name, return_value="ok"))
                stack.enter_context(patch.object(pipeline, "vggt_available", return_value=False))
                stack.enter_context(patch.object(pipeline, "capabilities", return_value={"canReconstruct": True}))
                pipeline.run(str(video), str(root / "scene"), str(root / "work"), "Photo", preset="refined",
                             reporter=Mock())
            self.assertEqual(mocks["stage_frames"].call_args.args[2], 5.0)
            self.assertEqual(mocks["stage_sharpness"].call_args.args[2], 1000)
            self.assertEqual(mocks["stage_sharpness"].call_args.args[-1], 3840)
            self.assertEqual(mocks["stage_poses"].call_args.args[2], "sequential_transitive")
            self.assertIn("--photo", mocks["stage_space"].call_args.args[-2])

    def test_explicit_trainer_and_robust_scale(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            frames = []
            for x in list(np.linspace(-1, 1, 99)) + [100]:
                pose = np.eye(4)
                pose[0, 3] = x
                frames.append({"transform_matrix": pose.tolist()})
            (root / "transforms.json").write_text(json.dumps({"frames": frames}))
            with patch.object(pipeline, "_run") as run, patch.dict("os.environ", {"PARALLAX_TRAINER": "gsplat"}):
                pipeline.stage_train(str(root), str(root / "train"), "refined", Mock())
            cmd = run.call_args.args[0]
            self.assertEqual(Path(cmd[1]).name, "train_photo.py")
            self.assertEqual(cmd[cmd.index("--iters") + 1], 35000)
            self.assertEqual(cmd[cmd.index("--cap") + 1], 3500000)
            self.assertEqual(run.call_args.kwargs["stall_timeout"], 900)
            factor = float(cmd[cmd.index("--scale-factor") + 1])
            self.assertGreater(factor, 10)
            self.assertLessEqual(factor, 100)
            self.assertEqual(cmd[cmd.index("--downscale-factor") + 1], "1")


if __name__ == "__main__":
    unittest.main()
