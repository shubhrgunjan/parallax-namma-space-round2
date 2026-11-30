"""Native Splatfacto with a bounded densification strategy for photographic jobs."""
from dataclasses import dataclass, field
from typing import Type

import torch
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import duplicate, split
from nerfstudio.models.splatfacto import SplatfactoModel, SplatfactoModelConfig


@dataclass
class CappedDefaultStrategy(DefaultStrategy):
    max_gaussians: int = 3_500_000

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step):
        remaining = self.max_gaussians - len(params["means"])
        if remaining <= 0:
            return 0, 0
        grads = state["grad2d"] / state["count"].clamp_min(1)
        high = torch.isfinite(grads) & (grads > self.grow_grad2d)
        small = params["scales"].exp().amax(dim=-1) <= self.grow_scale3d * state["scene_scale"]
        to_split = high & ~small
        if step < self.refine_scale2d_stop_iter:
            to_split |= state["radii"] > self.grow_scale2d
        # Each selected parent adds exactly one Gaussian. Do not both duplicate
        # and split the same parent (a small 3D splat can still be large on screen).
        to_duplicate = high & small & ~to_split
        candidates = to_duplicate | to_split
        if int(candidates.sum()) > remaining:
            scores = torch.where(candidates, grads.nan_to_num(), -torch.inf)
            selected = torch.zeros_like(candidates)
            selected[torch.topk(scores, remaining).indices] = True
            to_duplicate &= selected
            to_split &= selected
        n_duplicate, n_split = int(to_duplicate.sum()), int(to_split.sum())
        if n_duplicate:
            duplicate(params=params, optimizers=optimizers, state=state, mask=to_duplicate)
            to_split = torch.cat([to_split, torch.zeros(n_duplicate, dtype=torch.bool, device=to_split.device)])
        if n_split:
            split(params=params, optimizers=optimizers, state=state, mask=to_split,
                  revised_opacity=self.revised_opacity)
        assert len(params["means"]) <= self.max_gaussians
        return n_duplicate, n_split


@dataclass
class PhotoSplatfactoModelConfig(SplatfactoModelConfig):
    _target: Type = field(default_factory=lambda: PhotoSplatfactoModel)
    max_gaussians: int = 3_500_000


class PhotoSplatfactoModel(SplatfactoModel):
    def populate_modules(self):
        super().populate_modules()
        self.strategy = CappedDefaultStrategy(**vars(self.strategy), max_gaussians=self.config.max_gaussians)

    def load_state_dict(self, state_dict, **kwargs):
        # Trainer creates optimizers before loading the checkpoint. Replacing
        # Parameters here leaves those optimizers pointing at discarded tensors.
        # Resize storage while preserving Parameter identity and Adam bindings.
        state_dict = dict(state_dict)
        for name, parameter in self.gauss_params.items():
            if name in state_dict:
                state_dict[f"gauss_params.{name}"] = state_dict.pop(name)
            source = state_dict[f"gauss_params.{name}"]
            if parameter.shape != source.shape:
                parameter.data = torch.empty(source.shape, dtype=parameter.dtype, device=parameter.device)
                parameter.grad = None
        self.step = 30000  # same inference SH convention as native Splatfacto
        return torch.nn.Module.load_state_dict(self, state_dict, **kwargs)
