#!/usr/bin/env python3
"""
Unit tests for the pure helpers behind the hybrid plan layers. Standard library unittest plus numpy only.

    python3 test/test_plan_layers.py

  * scripts/plan_splat.py: similarity() and in_polygon(). That module imports only numpy (via scripts/gsio.py), so it
    is imported directly.
  * gen/plan_scene.py: polygon_area(), asset(), body() and WALK_UNDER. That module imports build_scene and physics at
    load time, which need trimesh and cv2. So only those definitions are read with ast and exec'd in a namespace that
    provides np and stub constants.
"""

import ast
import importlib.util
import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_plan_splat():
    path = os.path.join(ROOT, "scripts", "plan_splat.py")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("plan_splat", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(os.path.join(ROOT, "scripts"))
    return mod


def _load_plan_scene_defs():
    """Exec only polygon_area, asset, body and WALK_UNDER from gen/plan_scene.py, without its heavy imports."""
    path = os.path.join(ROOT, "gen", "plan_scene.py")
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    wanted = {"polygon_area", "asset", "body"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "WALK_UNDER" for t in node.targets):
            nodes.append(node)
    found = {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
    assert found == wanted, f"missing definitions in gen/plan_scene.py: {wanted - found}"
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {
        "np": np,
        "DENSITY": {"table": 300},
        "SOFT": set(),
        "STATIC_LABELS": {"cabinet"},
        "ANCHOR": {"table"},
    }
    exec(compile(module, path, "exec"), ns)
    return ns


splat = _load_plan_splat()
scene = _load_plan_scene_defs()


def rot_y(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def make_similarity(R, t, s):
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
# L-shape in (x, z): a 2 x 2 block with the top-right 1 x 1 corner removed.
L_SHAPE = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]])


class SimilarityTests(unittest.TestCase):
    def setUp(self):
        self.R = rot_y(0.7)
        self.t = np.array([3.0, -1.5, 2.25])
        self.s = 1.7
        self.T = make_similarity(self.R, self.t, self.s)

    def test_recovers_scale_and_rotation(self):
        R, t, s = splat.similarity(self.T)
        self.assertAlmostEqual(s, self.s, places=9)
        np.testing.assert_allclose(R, self.R, atol=1e-9)

    def test_rotation_is_orthonormal(self):
        R, _, _ = splat.similarity(self.T)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=9)

    def test_translation_is_returned(self):
        _, t, _ = splat.similarity(self.T)
        np.testing.assert_allclose(t, self.t, atol=1e-12)

    def test_reproduces_transform_of_points(self):
        R, t, s = splat.similarity(self.T)
        rng = np.random.default_rng(0)
        for x in rng.normal(size=(20, 3)):
            xh = np.append(x, 1.0)
            expected = (self.T @ xh)[:3]
            np.testing.assert_allclose(R @ x * s + t, expected, atol=1e-9)


class InPolygonTests(unittest.TestCase):
    def test_square_inside_and_outside(self):
        pts = np.array([[0.5, 0.5], [0.1, 0.9], [0.9, 0.1],
                        [-0.5, 0.5], [1.5, 0.5], [0.5, -0.5], [0.5, 1.5], [2.0, 2.0]])
        expected = np.array([True, True, True, False, False, False, False, False])
        np.testing.assert_array_equal(splat.in_polygon(pts, SQUARE), expected)

    def test_square_near_edges(self):
        pts = np.array([[0.001, 0.5], [0.999, 0.5], [0.5, 0.001], [0.5, 0.999],
                        [-0.001, 0.5], [1.001, 0.5], [0.5, -0.001], [0.5, 1.001]])
        expected = np.array([True, True, True, True, False, False, False, False])
        np.testing.assert_array_equal(splat.in_polygon(pts, SQUARE), expected)

    def test_l_shape_arms_inside_and_notch_outside(self):
        pts = np.array([
            [0.5, 0.5],   # bottom-left block
            [1.5, 0.5],   # bottom-right arm
            [0.5, 1.5],   # top-left arm
            [1.5, 1.5],   # removed corner: outside
            [2.5, 0.5],   # beyond the right arm
            [0.5, 2.5],   # above the top arm
            [1.2, 1.8],   # inside the notch's neighbour, outside the L
        ])
        expected = np.array([True, True, True, False, False, False, False])
        np.testing.assert_array_equal(splat.in_polygon(pts, L_SHAPE), expected)

    def test_l_shape_near_notch_edges(self):
        pts = np.array([
            [1.001, 1.5],   # just right of the notch's vertical edge: outside
            [0.999, 1.5],   # just left of it, in the top arm: inside
            [1.5, 0.999],   # just below the notch's horizontal edge, in the right arm: inside
            [1.5, 1.001],   # just above it, in the notch: outside
        ])
        expected = np.array([False, True, True, False])
        np.testing.assert_array_equal(splat.in_polygon(pts, L_SHAPE), expected)

    def test_vectorised_over_many_points(self):
        rng = np.random.default_rng(1)
        pts = rng.uniform(-0.5, 2.5, size=(5000, 2))
        got = splat.in_polygon(pts, L_SHAPE)
        self.assertEqual(got.shape, (5000,))
        self.assertEqual(got.dtype, bool)
        # Compare against a per-point evaluation of the same polygon.
        one_by_one = np.array([bool(splat.in_polygon(p[None, :], L_SHAPE)[0]) for p in pts])
        np.testing.assert_array_equal(got, one_by_one)
        # Coarse area check: the L has area 3; the sampled box [-0.5, 2.5]^2 has area 9.
        frac = got.mean()
        self.assertAlmostEqual(frac * 9.0, 3.0, delta=0.25)


class PolygonAreaTests(unittest.TestCase):
    def test_unit_square_area_is_one(self):
        self.assertAlmostEqual(scene["polygon_area"](SQUARE), 1.0, places=12)

    def test_triangle_area(self):
        tri = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]])
        self.assertAlmostEqual(scene["polygon_area"](tri), 6.0, places=12)

    def test_orientation_does_not_matter(self):
        self.assertAlmostEqual(scene["polygon_area"](SQUARE[::-1]), 1.0, places=12)


class AssetTests(unittest.TestCase):
    def _obj(self, **kw):
        o = {"id": "chair_1", "label": "chair", "center": [1.0, 0.5, 2.0], "size": [0.5, 1.0, 0.5],
             "footprint": [[0.75, 1.75], [1.25, 1.75], [1.25, 2.25], [0.75, 2.25]]}
        o.update(kw)
        return o

    def test_bottom_is_center_minus_half_height(self):
        a = scene["asset"](self._obj())
        self.assertAlmostEqual(a["bottom"], 0.5 - 1.0 / 2, places=9)

    def test_bottom_on_table_height(self):
        a = scene["asset"](self._obj(center=[0.0, 0.9, 0.0], size=[1.2, 0.8, 0.6]))
        self.assertAlmostEqual(a["bottom"], 0.5, places=9)

    def test_copies_footprint(self):
        a = scene["asset"](self._obj())
        self.assertEqual(a["footprint"], [[0.75, 1.75], [1.25, 1.75], [1.25, 2.25], [0.75, 2.25]])

    def test_footprint_defaults_to_empty_list(self):
        o = self._obj()
        del o["footprint"]
        self.assertEqual(scene["asset"](o)["footprint"], [])

    def test_identity_fields(self):
        a = scene["asset"](self._obj())
        self.assertEqual(a["id"], "chair_1")
        self.assertEqual(a["node"], "chair_1")
        self.assertEqual(a["label"], "chair")
        self.assertFalse(a["static"])
        self.assertFalse(a["locked"])


class BodyTests(unittest.TestCase):
    def _asset(self, label="chair", fp=None, bottom=0.0, height=1.0, static=False):
        if fp is None:
            fp = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]
        return {"node": "n1", "label": label, "footprint": fp, "bottom": bottom,
                "size": [0.5, height, 0.5], "static": static}

    def test_single_hull_with_twice_the_footprint_vertices(self):
        fp = [[0.0, 0.0], [0.5, 0.0], [0.6, 0.3], [0.5, 0.6], [0.0, 0.5]]
        b = scene["body"](self._asset(fp=fp))
        self.assertEqual(len(b["hulls"]), 1)
        self.assertEqual(len(b["hulls"][0]), 2 * len(fp))

    def test_y_values_are_bottom_and_top(self):
        b = scene["body"](self._asset(bottom=0.25, height=0.8))
        ys = sorted({p[1] for p in b["hulls"][0]})
        self.assertEqual(len(ys), 2)
        self.assertAlmostEqual(ys[0], 0.25, places=9)
        self.assertAlmostEqual(ys[1], 0.25 + 0.8, places=9)

    def test_anchored_label_has_zero_mass(self):
        b = scene["body"](self._asset(label="table", height=0.75))
        self.assertEqual(b["mass"], 0.0)
        self.assertFalse(b["dynamic"])

    def test_static_label_has_zero_mass(self):
        b = scene["body"](self._asset(label="cabinet"))
        self.assertEqual(b["mass"], 0.0)
        self.assertFalse(b["dynamic"])

    def test_static_flag_has_zero_mass(self):
        b = scene["body"](self._asset(label="chair", static=True))
        self.assertEqual(b["mass"], 0.0)
        self.assertFalse(b["dynamic"])

    def test_movable_mass_is_density_times_volume(self):
        # Default density 150 for an unlisted label; footprint area 0.25, height 0.4 -> volume 0.1 -> mass 15.
        b = scene["body"](self._asset(label="chair", height=0.4))
        self.assertTrue(b["dynamic"])
        self.assertAlmostEqual(b["mass"], 150 * 0.25 * 0.4, places=3)

    def test_movable_mass_clipped_to_upper_bound(self):
        # Area 1.0 x height 1.0 -> 150 kg/m^3 * 1 m^3 = 150, clipped to 60.
        fp = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        b = scene["body"](self._asset(label="chair", fp=fp, height=1.0))
        self.assertEqual(b["mass"], 60.0)

    def test_movable_mass_clipped_to_lower_bound(self):
        # Area 1e-4 x height 0.02 -> volume 2e-6 -> 150 * 2e-6 = 3e-4, clipped to 0.05.
        fp = [[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0, 0.01]]
        b = scene["body"](self._asset(label="chair", fp=fp, height=0.02))
        self.assertEqual(b["mass"], 0.05)

    def test_fewer_than_three_points_gives_none(self):
        self.assertIsNone(scene["body"](self._asset(fp=[])))
        self.assertIsNone(scene["body"](self._asset(fp=[[0.0, 0.0], [1.0, 1.0]])))

    def test_three_points_is_a_body(self):
        tri = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        b = scene["body"](self._asset(fp=tri))
        self.assertIsNotNone(b)
        self.assertEqual(len(b["hulls"][0]), 6)


class WalkUnderTests(unittest.TestCase):
    def test_walk_under_is_a_set_of_labels(self):
        self.assertIsInstance(scene["WALK_UNDER"], set)
        self.assertIn("light", scene["WALK_UNDER"])
        self.assertIn("rug", scene["WALK_UNDER"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
