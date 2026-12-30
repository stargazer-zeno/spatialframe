"""Synthetic cases for the MQ159 pre-call budget audit."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq159_cost import before_view, scheduled


class PreCall(unittest.TestCase):
    def test_equal_cost_within_fold_and_orientation_neutral(self):
        colors = np.array([[6., -2], [1., 1], [9., 8], [-4., -6], [-3., 1]])
        f = np.array([0, 0, 0, 2, 2])
        take, prob = before_view(colors, f)
        swapped, _ = before_view(-colors[:, ::-1], f)
        np.testing.assert_array_equal(take["swap"], [1, 0, 0, 0, 1])
        np.testing.assert_array_equal(take["weak"], [0, 1, 0, 0, 1])
        np.testing.assert_allclose(prob, [1/3, 1/3, 1/3, .5, .5])
        for k in take:
            np.testing.assert_array_equal(take[k], swapped[k])

    def test_no_outside_calls_or_off_by_one(self):
        branch = np.array([0, 1, 0, 1, 1], bool)
        np.testing.assert_array_equal(scheduled(np.array([1, 0, 1], bool), branch), [0, 1, 0, 0, 1])
        with self.assertRaises(ValueError):
            scheduled(np.ones(2, bool), branch)
        with self.assertRaises(ValueError):
            before_view(np.array([[np.nan, 1.]]), np.array([0]))
