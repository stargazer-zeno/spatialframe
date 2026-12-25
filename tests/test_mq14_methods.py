"""Synthetic tests for label-free MQ14 methods. Run unittest discover -s tests -p test_mq14_methods.py."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mq14_methods import methods, slots


def inputs(variant, n=2):
    shape = (n, 8, 4)
    scores = {variant: np.zeros(shape)}
    if variant == "full":
        scores["clear"] = np.ones(shape)
    prefix = "gray" if variant == "full" else variant
    for i in range(4):
        scores[f"{prefix}{i}"] = np.arange(n * 32).reshape(shape) + (i + 1)**2
    return scores, np.zeros((n, 4, 4, 4))


class RoutedMethods(unittest.TestCase):
    def test_physical_direction_under_display_reversal(self):
        q = [0, 0, 1, 1, 2, 2, 3, 3]
        e = [3, 1, 0, 2, 1, 3, 2, 0]
        d = [1, 3, 2, 0, 3, 1, 0, 2]
        o = [2, 2, 3, 3, 0, 0, 1, 1]
        for variant in ("full", "roll", "swap"):
            expected = (q, d, e, o) if variant == "swap" else (q, e, d, o)
            for actual, seq in zip(slots(2, variant), expected, strict=True):
                np.testing.assert_equal(actual, [seq, seq])

    def test_signed_mask_contrasts_and_available_controls(self):
        expected = {"direct", "route", "mask_query", "reverse", "mean_masks",
                    "neighbor", "neighbor_joint", "single", "single_joint"}
        for variant in ("full", "roll", "swap"):
            scores, single = inputs(variant)
            scores[variant][:] = -10
            out = methods(scores, single, variant)
            self.assertEqual(set(out), expected | ({"clear"} if variant == "full" else set()))
            self.assertTrue(all(x.shape == (2, 8, 4) for x in out.values()))
            np.testing.assert_equal(out["direct"], -10)
            if variant == "full":
                np.testing.assert_equal(out["clear"], 1)
            base = np.arange(64).reshape(2, 8, 4)
            np.testing.assert_equal(out["mean_masks"], base + 7.5)
            np.testing.assert_equal(out["mask_query"], base + np.repeat([1, 4, 9, 16], 2)[None, :, None])
            # Slot 0: masking slot 3 removes left evidence in original order.
            delta = 12 if variant == "swap" else -12
            np.testing.assert_equal(out["route"][:, 0], base[:, 0] + 1 + delta)
            np.testing.assert_equal(out["route"][:, 1], base[:, 1] + 1 - delta)
            np.testing.assert_equal(out["route"] + out["reverse"], 2 * out["mask_query"])

    def test_single_camera_and_neighbor_use_different_input_orders(self):
        scores, single = inputs("swap")
        # Slot 0 for group 0 holds physical camera 0, for group 1 camera 2.
        for g, shown in enumerate(([0, 3, 2, 1], [2, 1, 0, 3])):
            scores["swap"][g, ::2] = 2 * np.eye(4)[shown]
            single[g, :, 3] = 4 * np.eye(4)
        out = methods(scores, single, "swap")
        physical = [[3, 1, 2, 0, 1, 3, 0, 2],
                    [1, 3, 0, 2, 3, 1, 2, 0]]
        for name in ("neighbor", "neighbor_joint", "single", "single_joint"):
            np.testing.assert_equal(out[name], np.eye(4)[physical])

    def test_bijection_can_overrule_local_winner_and_abstain_on_ties(self):
        scores, single = inputs("full")
        table = np.array([[8, 7, 0, 0], [9, 1, 0, 0], [0, 0, 3, 0], [0, 0, 0, 4]])
        scores["full"][0] = table.repeat(2, axis=0)
        single[1] = table[:, None, :]
        # A partial ambiguity between cameras 0 and 1 invalidates the whole assignment.
        tied = table[[0, 0, 2, 3]]
        scores["full"][1] = tied.repeat(2, axis=0)
        single[0] = tied[:, None, :]
        out = methods(scores, single, "full")
        for name, group in (("neighbor", 0), ("single", 1)):
            np.testing.assert_equal(out[name][group, 2], table[0])
            winner = [3, 0, 1, 2, 0, 3, 2, 1]
            np.testing.assert_equal(out[name + "_joint"][group], np.eye(4)[winner])
            np.testing.assert_equal(out[name + "_joint"][1-group], 0)

    def test_nonfinite_or_wrong_shape(self):
        scores, single = inputs("roll")
        with self.assertRaises(ValueError):
            methods(scores, single[:, :, :3], "roll")
        scores["roll3"] = scores["roll3"].astype(float)
        scores["roll3"][0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            methods(scores, single, "roll")
        with self.assertRaises(ValueError):
            slots(2, "unknown")
