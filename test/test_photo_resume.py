"""Resume executes the absolute remaining budget and leaves provenance intact."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.photo_trainer import PhotoTrainer, Trainer
from scripts import train_photo


class ResumeBudgetTest(unittest.TestCase):
    def test_server_entrypoint_constructs_serializable_photo_config(self):
        with patch.object(sys, "argv", ["train_photo.py", "--data", "/tmp/input", "--out", "/tmp/output"]), \
                patch.object(train_photo, "train") as train, patch.object(train_photo, "prepare_source", return_value={}), \
                patch.object(train_photo, "preview_monitor"):
            train_photo.main()
        config = train.call_args.args[0]
        self.assertIs(config._target, PhotoTrainer)
        self.assertEqual(config.max_num_iterations, 35000)
        self.assertEqual(config.pipeline.datamanager.cache_images, "cpu")
        self.assertEqual(config.pipeline.datamanager.cache_images_type, "uint8")

    def test_resume_runs_remaining_steps(self):
        trainer = object.__new__(PhotoTrainer)
        trainer.config = SimpleNamespace(max_num_iterations=35000)
        trainer._start_step = 2001
        with patch.object(Trainer, "train", autospec=True) as train:
            train.side_effect = lambda self: self.config.max_num_iterations
            self.assertEqual(trainer.train(), 32999)
        self.assertEqual(trainer.config.max_num_iterations, 35000)

    def test_completed_checkpoint_does_not_train(self):
        trainer = object.__new__(PhotoTrainer)
        trainer.config = SimpleNamespace(max_num_iterations=35000)
        trainer._start_step = 35000
        with patch.object(Trainer, "train") as train:
            trainer.train()
            train.assert_not_called()
