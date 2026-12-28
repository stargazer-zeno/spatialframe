"""Synthetic MQ99 recount checks for axes, tie handling and subgroup support.

python -B -m unittest discover -s tests -p 'test_mq99_recount.py' -v
No model outputs or annotation files are needed.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq99_recount import bounds, breakdown, choices, ORDER, recode, VIEWS


class Recount(unittest.TestCase):
    def test_orientation_and_arms(self):
        _, v = recode(dict(keys=ORDER, logits=[[10, 10+i] for i in (1, -2, -3, 4, -4, 2, 7, -1)]))
        self.assertEqual(v, [[1, 3, -4, -7], [-2, -4, 2, 1]])
        self.assertEqual(choices(v), [-1, -1])
        self.assertEqual(choices(v, VIEWS["red_first"]), [1, -1])
        self.assertEqual(choices(v, VIEWS["A_left"]), [-1, 0])

    def test_invalid(self):
        for keys, values in ((ORDER[::-1], [[0, 1]]*8), (ORDER, [[0, 1]]*7),
                             (ORDER, [[1, float("nan")]]*8)):
            with self.assertRaises(ValueError):
                recode(dict(keys=keys, logits=values))

    def test_four_way_partitions(self):
        a, b, t, m = [1]*4, [-1]*4, [1, 2, -2, -1], [1, -1, 1, 1]
        x = np.array([[a, b], [b, a], [a, t], [t, b], [m, t], [t, t], [m, b]])
        z = breakdown(x, np.ones(7, int))
        self.assertEqual(z["stable_opposite"], 2)
        self.assertEqual(z["needed_elsewhere"], 29)
        self.assertEqual(z["stable"]["both"]["net"], 0)
        self.assertEqual(z["stable"]["X_only"]["n"], 1)
        self.assertEqual(z["stable"]["M_only"]["n"], 2)
        self.assertEqual(z["stable"]["neither"]["n"], 2)
        self.assertEqual(z["ties"]["both"]["n"], 1)
        self.assertEqual(z["ties"]["M_only"]["net"], 2)
        self.assertEqual(z["net_both_answered"], 1)

    def test_zero_is_not_a_stable_choice(self):
        x = np.array([[[1e-12]*4, [2., 0., 2., 2.]]])
        z = breakdown(x, np.ones(1, int))
        self.assertEqual(z["stable"]["neither"]["harm"], 1)
        self.assertEqual(z["ties"]["X_only"]["n"], 1)
        self.assertEqual(z["net_both_answered"], 0)

    def test_bounds(self):
        z = bounds(np.array([[.25, -.25], [-1., 2.]]), np.array([1, -1]))
        self.assertEqual(z["0.125"], dict(net=[1, 2], uncertain=[1, 1]))
        self.assertEqual(z["1.0"], dict(net=[-1, 2], uncertain=[2, 2]))
