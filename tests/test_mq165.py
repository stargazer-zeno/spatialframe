"""Synthetic coverage for the MQ165 response audit. Run via unittest discovery."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq165_lock import complete
from mq165_stats import signals, comparisons, blocks, coverage, sign, ARMS

same = np.testing.assert_array_equal


def data(x, y):
    z = np.zeros((len(x), 2, 10))
    z[:, :, 8:10] = np.array(x)[:, None, None]*np.array([1, -1])[None, :, None]
    z[:, :, 4:6] = np.array(y)[:, None, None]
    return z


def example():
    arms = {k: data([0., 0.], [0., 0.]) for k in ARMS}
    arms.update(E=data([2, 4], [8, 1]), X=data([-1, 2], [2, 5]),
                N=data([6, 8], [0, 0]), L=data([-5, 4], [1, 1]))
    return arms, np.array([-1, 1]), np.array([1, -1])


class TestOrientation(unittest.TestCase):
    def test_signed_effects_and_word_average(self):
        g, _, v, _ = signals(*example())
        np.testing.assert_allclose(g, [[-1.5, 3, 5], [1, -4, 4]])
        np.testing.assert_allclose(v["plus"], [2.5, 1])

    def test_reversing_pose_changes_decoder_but_not_right_word_effect(self):
        raw, h, a = example()
        old, _, pred, _ = signals(raw, h, a)
        raw["E"], raw["X"] = raw["X"], raw["E"]
        g, _, votes, _ = signals(raw, -h, a)
        same(g[:, 0], old[:, 0])
        same(votes["plus"], -pred["plus"])

    def test_alias_symmetry(self):
        raw, h, a = example()
        g, _, votes, _ = signals(raw, h, a)
        raw["N"], raw["R"] = raw["R"], raw["N"]
        after, _, swapped, _ = signals(raw, h, -a)
        same(g, after)
        same(votes["alias"], swapped["alias"])

    def test_shared_word_bias_cancels(self):
        raw, h, a = example()
        initial = signals(raw, h, a)[2]
        for k in ("E", "X"):
            raw[k][:, :, 4:6] += 100
        other = signals(raw, h, a)[2]
        np.testing.assert_allclose(initial["Z"], other["Z"])
        self.assertTrue(np.all(other["even"] > initial["even"]))

    def test_complete_preserves_anatomical_vote_and_singletons(self):
        raw, h, a = example()
        scores = signals(raw, h, a)[2]
        ans = complete(np.array([3, -1, 1, 0, 2, 3]), np.array([0, 1, -1, 1, -1, 0]), scores)
        same(ans["B"], [-1, -1, 1, 1, -1, 1])
        same(ans["plus"], [1, -1, 1, 1, -1, 1])

    def test_reject_bad_shapes_and_nonfinite(self):
        raw, h, a = example()
        self.assertRaises(ValueError, signals, raw, h, 0*a)
        raw["N"][1, 1, 0] = np.nan
        self.assertRaises(ValueError, signals, raw, h, a)
        self.assertRaises(ValueError, complete, np.array([3, 3]), h, dict(plus=a[:1]))


class TestCoupling(unittest.TestCase):
    def setUp(self):
        self.topic = np.array([1, 1, 2, 2, 2, 3])
        self.d = np.arange(6, dtype=float)
        self.g = np.stack(([1, 0, 2, 3, 4, 5], -self.d, self.d*0), 1)
        self.cells = [np.arange(2), np.arange(2, 5)]

    def compute(self):
        return comparisons(self.d, self.g, self.cells, self.topic, 3, draws=512)

    def test_unequal_sizes_and_ties(self):
        out = self.compute()
        self.assertEqual(out["score"], {"V": 0., "W": -1., "T": 0., "V-W": 1., "V-T": 0.})
        self.assertEqual(out["pairs"], {"V": [3, 1, 0], "W": [0, 4, 0], "T": [0, 0, 4]})
        self.assertEqual(out["deletion"]["V"]["low"], -1.)
        self.assertEqual(out["deletion"]["V"]["high"], 1.)

    def test_group_inputs(self):
        pos = np.ones(6, int)
        cells = blocks(self.topic, pos, pos)
        same(cells[1], self.cells[1])
        b = coverage(cells, self.d, self.topic)
        self.assertEqual((b["same_source"], b["same_cluster"], b["unmatched"]), (0, 4, 1))
        for j in range(3):
            values = [pos.copy() for _ in range(3)]
            values[j][1] = -1
            self.assertEqual(len(blocks(self.topic, *values)), 1)

    def test_constant_and_at_tolerance(self):
        self.d[:] = 0.
        self.d[1] = 1e-12
        out = self.compute()
        self.assertEqual(out["pairs"]["W"], [0, 0, 4])
        self.assertEqual(out["null"]["V"]["upper"], 1.)
        same(sign(np.array([1e-12, -1.001e-12])), [0, -1])

    def test_repeatability_and_common_permutations(self):
        self.g[:, 1] = self.g[:, 0]
        a, b = self.compute(), self.compute()
        self.assertEqual(a, b)
        self.assertEqual(a["null"]["W"], a["null"]["V"])
        self.assertEqual(a["interval"]["V-W"], [0., 0.])

    def test_removing_topic_drops_all_its_cells(self):
        self.topic[2:5] = 1
        self.assertIsNone(self.compute()["deletion"])
        self.cells = []
        self.assertIsNone(self.compute())

    def test_crossing_topics_or_reusing_rows_fails(self):
        self.topic[1] = 2
        self.assertRaises(ValueError, self.compute)
        self.assertRaises(ValueError, coverage, self.cells*2, self.d, self.topic)
