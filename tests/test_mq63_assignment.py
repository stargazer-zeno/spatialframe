"""Run unittest discover -s tests -p 'test_mq63*.py' for palette sensitivity."""
import itertools
from pathlib import Path
import sys
import unittest
from collections import Counter

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq63_assignment import joint, alternative, summarize


class Palette(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(20261226)
        for n in range(1, 9):
            l, u = rng.integers(2, size=(2, n+1, 2))
            u[-1] = l[-1]
            eligible = np.arange(n+1) != n
            exact = Counter()
            for choices in itertools.product((0, 1), repeat=n):
                answer = l[-1].copy()
                for i, choice in enumerate(choices):
                    answer += (l if choice else u)[i]
                exact[tuple(answer)] += 1
            self.assertEqual(joint(l, u, eligible), exact)
            self.assertEqual(alternative(l, u, eligible), exact)
            self.assertEqual(summarize(l, u, eligible, {})["assignments"], str(2**n))

    def test_shared_palette(self):
        l = np.array([[1, 0]])
        u = 1-l
        s = summarize(l, u, np.array([True]), {"both": [1, 1]})
        self.assertEqual(s["models"]["q4"]["meet"]["both"], .5)
        self.assertEqual(s["models"]["q8"]["meet"]["both"], .5)
        self.assertEqual(s["joint"]["both"], 0)
        self.assertEqual(s["covariance"], -.25)

    def test_large_mass(self):
        l = np.ones((240, 2))
        report = summarize(l, l, np.arange(240) < 180, {"perfect": [240, 240]})
        self.assertEqual(report["assignments"], str(2**180))
        self.assertEqual(report["models"]["q4"]["central"], [240, 240])
        self.assertEqual(report["joint"]["perfect"], 1.)

    def test_ineligible_change(self):
        with self.assertRaises(ValueError):
            joint(np.ones((3, 2)), np.zeros((3, 2)), np.full(3, False))
