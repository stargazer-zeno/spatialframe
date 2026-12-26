"""Synthetic MQ49 supplementary checks. Run unittest discover -s tests -p 'test_mq49*.py'."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq49_audit import decompose


class Contributions(unittest.TestCase):
    def test_one_prompt_multiple_strata(self):
        y = np.ones(6, dtype=int)
        a = np.ones((6, 4))
        b = a.copy()
        a[1] *= -1
        b[3] *= -1
        b[5, :2] *= -1
        r = decompose([(0, 1, 7), (2, 3, 7), (4, 5, 8)], a, b, [1, 1, -1, 1, 0, 1], y)
        self.assertEqual(r["contributions"], {"same": 25, "opposite": -25, "missing": -25})
        self.assertEqual(r["pp"], -25)
        self.assertEqual(r["leave_one_out"], [-50, 0])

    def test_no_replicates(self):
        v = np.ones((2, 4))
        args = (v, v, [1, 1], [1, 1])
        self.assertEqual(decompose([], *args), {"n": 0})
        self.assertIsNone(decompose([(0, 1, 3)], *args)["leave_one_out"])
