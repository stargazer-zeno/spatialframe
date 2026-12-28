"""Synthetic MQ117 checks for continuity, sealed selection and exact allocation counts."""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq117_select import continuity, select
from mq117_decode import increment
from mq117_random import exact
from mq117_score import differences, metrics


class ReviewTests(unittest.TestCase):
    def test_not_a_side_flip(self):
        args = (30, 25), 1
        self.assertEqual(continuity(*args, None, (60, 80)), ("unlinked", 0.))
        for pair in ([None, None], [(25, 25), (35, 25)], [(48, 25), None]):
            self.assertEqual(continuity(*args, pair, (60, 80)), ("lost", 0.))

    def test_direction_and_scale(self):
        self.assertEqual(continuity((0, 0), 0, [(3, 4), None], (60, 80)), ("stable", .05))
        self.assertEqual(continuity((0, 0), 1, [(3, 4), None], (60, 80)), ("conflict", 0.))
        self.assertEqual(continuity((0, 0), 0, [(0, 20), (0, 2)], (60, 80)), ("conflict", 0.))
        self.assertEqual(continuity((0, 0), 0, [(0, 20), (0, 2)], (6, 8)), ("lost", 0.))

    def test_allocation_is_order_invariant(self):
        d = dict(ids=np.arange(48), part=np.repeat(["foot", "leg"], 24),
                 side=np.tile([1, -1], 24), confidence=np.arange(48)/100+.5,
                 state=np.array(["unlinked"]*24+["stable"]*24), distance=np.r_[np.zeros(24), np.arange(24)/1000])
        d["side"][0] = 0
        chosen, tie = select(d, "continuity")
        self.assertEqual((sum(chosen[:24]), sum(chosen[24:]), sum(tie)), (6, 7, 23))
        self.assertFalse(chosen[0])
        self.assertTrue(chosen[-7:].all())
        reversed_d = {k: v[::-1] for k, v in d.items()}
        same, _ = select(reversed_d, "continuity")
        np.testing.assert_array_equal(chosen, same[::-1])
        weak, _ = select(d, "confidence")
        self.assertTrue(weak[1:7].all() and weak[24:31].all())

    def test_joint_and_ties(self):
        z = np.array([[-1, 1, -1], [-1, -1, -1], [0, 1, -1]])
        row = metrics(z, np.ones(3))
        self.assertEqual((row["failed_together"], row["wrong_side_together"]), (2, 1))
        self.assertEqual(row["unanswered"], [0, 0, 1])

    def test_diversity_alone(self):
        v = np.array([[-1, 1]]*3)
        d = {k+"_V": v[j] for j, k in enumerate(("q4", "q8", "iv"))}
        d.update(q4_D=np.array([1, -1]), q8_D=v[1], iv_D=v[2])
        change = differences(d, np.ones(2))
        self.assertEqual((change[:3].sum(), change[3].sum()), (0, 1))

    def test_combined_distribution_matches_enumeration(self):
        x = np.array([[1, 0, -1, 0, 1], [0, 0, 0, 1, -1], [0, 0, 0, 1, 0], [1, 0, 0, 1, 0]])
        parts = [(np.arange(3), 2), (np.arange(3, 5), 1)]
        use = np.array([1, 1, 0, 0, 1], bool)
        stat = exact(x, parts, {"A": use})
        expected = Counter()
        for a, b in product(combinations(range(3), 2), combinations(range(3, 5), 1)):
            z = x[:, list(a+b)].sum(1)
            expected[f"{sum(z[:3])},{z[3]}"] += 1
        self.assertEqual(stat["assignments"], 6)
        self.assertEqual(stat["joint"]["counts"], dict(expected))
        self.assertEqual(stat["q4"]["mean"], .5)

    def test_degenerate_and_invalid_strata(self):
        x = np.zeros((4, 3), int)
        mask = np.array([False, True, True])
        ok = [(np.arange(1), 0), (np.arange(1, 3), 2)]
        self.assertEqual(exact(x, ok, {"a": mask})["joint"]["counts"], {"0,0": 1})
        with self.assertRaises(ValueError):
            exact(x, ok, {"a": ~mask})
        with self.assertRaises(ValueError):
            exact(x, ok+ok, {"a": mask})

    def test_cost_and_encoding_reuse(self):
        d = dict(tiles=np.array([2, 8, 4]), cost_D=np.array([1120, 4200, 2180]))
        self.assertEqual(increment(d, np.array([True, False, True])),
                         dict(inputs=4, encoded_tiles=6, tiles=12, tokens=3300))


if __name__ == "__main__":
    unittest.main()
