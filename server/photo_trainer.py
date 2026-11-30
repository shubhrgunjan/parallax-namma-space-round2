"""Use an absolute training budget when resuming native Nerfstudio."""
from dataclasses import dataclass, field
from typing import Type

from nerfstudio.engine.trainer import Trainer, TrainerConfig


@dataclass
class PhotoTrainerConfig(TrainerConfig):
    _target: Type = field(default_factory=lambda: PhotoTrainer)


class PhotoTrainer(Trainer):
    def train(self):
        target = self.config.max_num_iterations
        # Native Trainer adds max_num_iterations to _start_step. Keep the saved
        # config's absolute budget but execute only the remaining iterations.
        remaining = target - self._start_step
        if remaining <= 0:
            return
        self.config.max_num_iterations = remaining
        try:
            return super().train()
        finally:
            self.config.max_num_iterations = target
