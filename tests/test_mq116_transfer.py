"""Synthetic MQ116 controls for route priorities, prompt drift, costs and ties."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq116_inputs import overlays
from mq116_decode import routes, recovery, budget
from mq116_score import joint, scopes
from mq116_ties import transitions
from mq116_audit import reconstruct


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.d = dict(ids=np.arange(5), side=np.array([0, 1, 0, -1, 0]),
                      question=np.array([0, 0, 1, 1, 0], bool), gap=np.array([0, 1, 1, 1, 1], bool),
                      tiles=np.arange(1, 6), cost_E=np.full(5, 100), part=np.array(["foot"]*5))

    def test_priority(self):
        r = routes(self.d)
        np.testing.assert_array_equal(r["P"][1], [0, 1, 0, 0, 0])
        np.testing.assert_array_equal(r["V"][0], [0, 0, 1, 0, 0])
        np.testing.assert_array_equal(r["V"][1], r["S"][1])
        self.d["side"][0] = -1
        with self.assertRaises(ValueError):
            routes(self.d)

    def test_partitions(self):
        m = scopes(self.d)
        np.testing.assert_array_equal(m["overlap"], [0, 0, 0, 1, 0])
        np.testing.assert_array_equal(sum(m[k] for k in ("original", "single", "extra", "residual")),
                                      np.ones(5))

    def test_budget(self):
        r = routes(self.d)
        v, s = [budget(self.d, *r[a], np.full(5, 130)) for a in ("V", "S")]
        self.assertEqual(v, dict(inputs=6, tokens=330, tiles=18, encoded_tiles=13))
        self.assertEqual(s, dict(inputs=6, tokens=300, tiles=18, encoded_tiles=10))
        with self.assertRaises(ValueError):
            budget(self.d, r["P"][0], r["V"][1], np.zeros(5))

    def test_disjoint(self):
        base, rule, depth, gap = map(np.array, ([1, -1, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1]))
        _, k = overlays(base, rule, depth, gap.astype(bool))
        np.testing.assert_array_equal(k, [-1, 1, 0])
        with self.assertRaises(ValueError):
            overlays(base, rule, rule, gap.astype(bool))
        with self.assertRaises(ValueError):
            overlays(base, rule, depth, ~gap.astype(bool))

    def test_explicit_drift(self):
        z = np.zeros((2, 10))
        z[0, 8] = 2
        d = dict(ids=np.array([1]), question=np.array([True]), order=np.array([-1]),
                 tiles=np.ones(1), archived=z[None].copy(), restore=np.array([-1]),
                 cost_restore=np.array([600]))
        v = dict(logits=z.tolist(), tokens=[300, 300], tiles=1, views=2)
        rows = [dict(i=1, scores=dict(E=v, L=v, N=v))]
        self.assertEqual(recovery(d, rows), 0)
        self.assertEqual(d["restore_L"][0], -1)
        v["logits"][0][0] = .26
        with self.assertRaises(ValueError):
            recovery(d, rows)

    def test_joint(self):
        y = np.ones(4)
        self.assertEqual(joint([np.array(x) for x in [[1, 0, -1, -1], [1, 1, 0, -1], [1, 1, 1, 0]]], y),
                         [1, 1, 1, 1])

    def test_tie_accounting(self):
        t = transitions(np.array([0, 0, 1, -1, -1]), np.array([1, -1, -1, 1, 1]), np.ones(5))
        self.assertEqual((t["net_ties"], t["net_binary"], t["changed"]), (1, 1, 5))
        self.assertEqual(t["matrix"][2], [1, 1, 0])

    def test_archived_only(self):
        self.d.update(rule=np.array([1, 0, 0, 0, 0]), depth=np.zeros(5), E=-np.ones(5),
                      restore=np.ones(5), cost_restore=np.full(5, 130))
        pred, cost = reconstruct(self.d, [])
        np.testing.assert_array_equal(pred["V"], [1, 1, 1, -1, -1])
        np.testing.assert_array_equal(pred["P"], [1, 1, 1, 1, -1])
        self.assertNotIn("V_L", pred)
        self.assertEqual(cost["P"]["inputs"], 8)


if __name__ == "__main__":
    unittest.main()
