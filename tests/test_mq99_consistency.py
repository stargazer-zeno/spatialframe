"""MQ99 offline algebra tests. No data, model or labels are required.

python -B -m unittest discover -s tests -p 'test_mq99_consistency.py' -v
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq99_consistency import projection, location, decompose, cells


class Contrast(unittest.TestCase):
    def test_null_projection(self):
        p = projection([[3, -1], [-1, 3], [2, 2], [0, 0], [3, -3]])
        self.assertEqual(p["all_agree"], 1)
        self.assertEqual(p["projected_all_agree"], 3)
        self.assertEqual(p["changed_pooled"], 0)
        self.assertGreater(p["mean_squared_residual"], 0.)

    def test_four_cells(self):
        x = np.array([[[3., -1.], [-1., 3.]], [[2., 2.], [2., 2.]],
                      [[1., 0.], [1., 2.]], [[1., 2.], [-3., -1.]]])
        v = cells(x)
        self.assertEqual(v["stable_marginals"], 3)
        self.assertEqual(v["hidden_flip_no_tie"], 1)
        self.assertEqual(v["hidden_tie_only"], 1)
        self.assertEqual(v["unanimous"], 1)
        np.testing.assert_array_equal(decompose(x)[0], [1., 0., 0., 2.])

    def test_ordinal_swap(self):
        x = np.arange(56).reshape(-1, 2, 2)
        coef = decompose(x)
        np.testing.assert_array_equal(decompose(x[:, ::-1]), coef*[1, -1, 1, -1])
        np.testing.assert_array_equal(decompose(x[:, :, ::-1]), coef*[1, 1, -1, -1])

    def test_cartesian_partition(self):
        x = np.array(list(product((-3, -1, 0, 1, 3), repeat=4))).reshape(-1, 2, 2)
        r = cells(x)
        expected = [0, 0, 0, 0]
        for a in x:
            if any((s == 0).any() or s.min()*s.max() < 0 for s in (a.sum(0), a.sum(1))):
                continue
            flip = a.min() < 0 < a.max()
            key = (2 if flip else 3) if 0 in a else int(flip)
            expected[key] += 1
        self.assertEqual(expected, [r["unanimous"], r["hidden_flip_no_tie"],
                                    r["hidden_flip_with_tie"], r["hidden_tie_only"]])
        self.assertEqual(sum(expected), r["stable_marginals"])

    def test_single_letter_vs_body(self):
        # Raw B chosen everywhere is not a stable anatomical choice.
        aligned = np.array([[[1., -1.], [1., -1.]]])
        self.assertEqual(cells(aligned)["stable_marginals"], 0)
        np.testing.assert_array_equal(decompose(aligned)[0], [0, 0, 1, 0])
        self.assertEqual(cells(abs(aligned))["unanimous"], 1)

    def test_loose_stability(self):
        a = np.array([[[1, 1], [-1, 1], [0, 0], [1, 1]],
                      [[1, 1], [-1, -1], [1, 1], [1, 1]],
                      [[-1, -1], [-1, -1], [-1, -1], [-1, -1]]])
        res, diff = location(a, [1, 1, 2])
        self.assertEqual(res["all_stable"], 2)
        self.assertEqual(res["all_stable_same_side"], 1)
        self.assertEqual(res["both_stable_but_changed_question"], [1, 0])
        np.testing.assert_array_equal(diff, [2, 0, 0])

    def test_discard_invalid(self):
        for x in ([], [[[1, np.inf], [0, 0]]], np.ones((3, 4, 2)), np.ones((0, 2, 2))):
            with self.assertRaises(ValueError):
                cells(x)
        with self.assertRaises(ValueError):
            location(np.ones((2, 4, 2))*2, [0, 1])
        with self.assertRaises(ValueError):
            projection([[1., 2., 3.]])


if __name__ == "__main__":
    unittest.main()
