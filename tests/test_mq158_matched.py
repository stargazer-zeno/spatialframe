"""Independent small examples for the MQ158 matched switch comparison."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq158_matched import allocate, CONTROLS


class Matched(unittest.TestCase):
    def test_strata_ties_direction_and_excluded_rows(self):
        # Two proposals in cell one, three in cell two, one compulsory change,
        # one empty quota, then an inactive candidate, a zero and a non-change.
        active = np.ones(10, dtype=bool)
        active[7] = False
        old = np.array([1, -1, 1, 1, 1, 1, 1, 1, 1, -1])
        scores = {k: np.array([4, 1, 1, -3, -4, 3, -1, -1, 0, -1.]) for k in CONTROLS}
        scores.update(multi2=np.array([-2, 2, -2, -2, -1, -1, -1, -1, 0, -1.]),
                      body=np.array([1, 1, -1, 1, -1, -1, 0, -1, -1, -1.]))
        folds = np.array([0, 0, 1, 1, 1, 0, 1, 1, 0, 0])
        part = np.array(list("hhhhhffhfh"))
        _, masks, prob, cells = allocate(active, old, scores, folds, part)
        self.assertEqual(len(cells), 4)
        np.testing.assert_allclose(prob, [.5, .5, 2/3, 2/3, 2/3, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(np.flatnonzero(masks["confidence"]), [0, 2, 3, 5])
        np.testing.assert_array_equal(np.flatnonzero(masks["agreement"]), [1, 2, 4, 5])
        for name in CONTROLS:
            np.testing.assert_array_equal(np.flatnonzero(masks[name]), [1, 3, 4, 5])

    def test_no_proposals(self):
        x = np.ones(5)
        scores = {k: x for k in (*CONTROLS, "body", "multi2")}
        _, masks, prob, cells = allocate(x == 1, x, scores, x, x)
        self.assertFalse(cells)
        self.assertFalse(prob.any())
        self.assertFalse(any(v.any() for v in masks.values()))
