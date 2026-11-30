"""CPU regressions for bounded growth, optimizer state, and checkpoint resume."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.photo_model import CappedDefaultStrategy, PhotoSplatfactoModel


def scene(n):
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.randn(n, 3)),
        "scales": torch.nn.Parameter(torch.full((n, 3), -8.0)),
        "quats": torch.nn.Parameter(torch.tensor([[1., 0, 0, 0]]).repeat(n, 1)),
        "opacities": torch.nn.Parameter(torch.zeros(n, 1)),
    })
    optimizers = {name: torch.optim.Adam([p]) for name, p in params.items()}
    sum(p.square().sum() for p in params.values()).backward()
    for optimizer in optimizers.values():
        optimizer.step()
        optimizer.zero_grad()
    return params, optimizers


class BudgetTest(unittest.TestCase):
    def test_duplicates_respect_budget_and_keep_adam_state_aligned(self):
        params, optimizers = scene(8)
        strategy = CappedDefaultStrategy(max_gaussians=10)
        state = {"count": torch.ones(8), "grad2d": torch.arange(1., 9.), "scene_scale": 1.0}
        duplicated, split = strategy._grow_gs(params, optimizers, state, 5000)
        self.assertEqual((duplicated, split), (2, 0))
        self.assertEqual(len(params["means"]), 10)
        for name, p in params.items():
            self.assertIs(optimizers[name].param_groups[0]["params"][0], p)
            self.assertEqual(optimizers[name].state[p]["exp_avg"].shape, p.shape)
        self.assertEqual(strategy._grow_gs(params, optimizers, state, 5100), (0, 0))

    def test_screen_splitting_cannot_duplicate_the_same_parent_twice(self):
        params, optimizers = scene(8)
        strategy = CappedDefaultStrategy(max_gaussians=11, refine_scale2d_stop_iter=4000)
        state = {"count": torch.ones(8), "grad2d": torch.arange(1., 9.),
                 "radii": torch.ones(8), "scene_scale": 1.0}
        duplicated, split = strategy._grow_gs(params, optimizers, state, 2000)
        self.assertEqual(duplicated, 0)
        self.assertEqual(split, 3)
        self.assertEqual(len(params["means"]), 11)

    def test_checkpoint_load_preserves_optimizer_parameter_identity(self):
        model = PhotoSplatfactoModel.__new__(PhotoSplatfactoModel)
        torch.nn.Module.__init__(model)
        model.gauss_params, optimizers = scene(2)
        original = model.gauss_params["means"]
        saved, saved_optimizers = scene(5)
        state = {f"gauss_params.{name}": p.detach().clone() for name, p in saved.items()}
        model.load_state_dict(state)
        self.assertIs(model.gauss_params["means"], original)
        self.assertIs(optimizers["means"].param_groups[0]["params"][0], original)
        self.assertEqual(original.shape, (5, 3))
        torch.testing.assert_close(original, state["gauss_params.means"])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(saved_optimizers[name].state_dict())
        before = original.detach().clone()
        sum(p.square().sum() for p in model.gauss_params.values()).backward()
        for optimizer in optimizers.values():
            optimizer.step()
        self.assertFalse(torch.equal(before, original))


if __name__ == "__main__":
    unittest.main()
