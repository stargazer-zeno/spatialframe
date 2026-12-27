"""Synthetic MQ70 tests. Run unittest discover -s tests -p 'test_mq70*.py'."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq69_replay import policy
from mq70_predict import CROSS, FIELDS, predict, programs
from mq70_score import decompose, fixed, gates, reallocate, take
from mq70_verify import parameters


class Transfer(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(17)
        self.a, self.b = [{k: r.normal(size=(3, 15)) for k in "OK"} for _ in range(2)]
        n = 38
        self.data = dict(h=np.r_[r.choice([-1, 1], n-2), 0, 0],
                         single=np.r_[np.zeros(n-1), 1], screen=r.normal(size=(n, 2)),
                         direct=r.normal(size=(n, 2)), j=r.integers(0, 2, n))
        self.specs = programs(self.a, self.b, "hash")

    def test_parameter_origin(self):
        for name, (_, w) in self.specs.items():
            np.testing.assert_allclose(w, parameters(name, self.a, self.b))
        self.assertEqual(len(self.specs), 26)
        self.assertEqual(len(programs(self.a, self.b, "red")), 20)

    def test_no_label(self):
        with self.assertRaises(ValueError) as ctx:
            predict(dict(self.data, y=np.ones(38)), self.specs, {}, "hash")
        self.assertIn("observation schema", str(ctx.exception))

    def test_budget_and_fixed_list(self):
        p = {k: policy(self.data, "hash", *v) for k, v in self.specs.items()}
        for name, (_, reads, used) in p.items():
            self.assertEqual(int(reads.sum(0) @ [1, 1, 2]), 36+18+8+2)
            self.assertTrue(used[-2])
            self.assertFalse(used[-1])
            if name in CROSS:
                np.testing.assert_array_equal(p[name[:2]+"always"][1], reads)
                self.assertEqual(sum(p[name[:2]+"never"][2]), 1)

    def test_partial_copies(self):
        w = np.array([[4, 3, 2], [2, 0, 4], [0, 0, 0]])
        pick = take(w, np.array([1, 0, 2]), np.array([5, 4, 0]))
        np.testing.assert_array_equal(pick, [[2, 3, 0], [2, 0, 2], [0, 0, 0]])

    def test_resampling_unpaired(self):
        d = {}
        for name in ("XXX", "R"):
            for f, value in zip(FIELDS, policy(self.data, "hash", *self.specs[name])):
                d[name+f] = value
        # Same paired batch, twice as many fallback rows. Numerator unchanged.
        ix = np.r_[np.zeros(36, int), 1, 1]
        w = np.array([[1, 1], [1, 2], [0, 2]])
        z = reallocate(self.data, d["R"], d, self.specs["XXX"][1], ix, w)
        self.assertAlmostEqual(38*z[0], 40*z[1])
        self.assertEqual(z[2], 0)
        self.assertLess(z[0], 0)

    def test_interaction(self):
        v = {k: 2*(k[0] == "X")+6*(k[1:] == "XX") for k in CROSS}
        self.assertEqual(decompose(v, 0), [2, 3, 3])
        self.assertEqual(decompose(v, 1), [0, 3, 3])

    def test_minimum_inside_each_draw(self):
        d = {k: np.ones(6) for k in ("R", "KX", "C", "K", "NNN", "XXX")}
        d["XXX"][[0, 4]] = -1
        a = fixed(d, np.ones(6), np.tile(["hand", "foot", "leg"], 2),
                  np.repeat([0, 1], 3), np.array([[2, 0], [0, 2]]))
        self.assertEqual(a["R"]["worst"], {"pp": -50., "ci": [-100., -100.]})

    def test_gate_requires_both_intervals(self):
        controls = {k: dict(pp=0) for k in ("K", "NNN", "C")}
        f = dict(gaps=dict(controls, R=dict(ci=[.1, .4], worst=dict(pp=0))), rerank_ci=[0, .4])
        other = dict(arms=dict(XXX=dict(all=1), R=dict(all=1)))
        q = dict(mirror=dict(hash=f, red=other, blue=other), held=dict(hash=other))
        self.assertFalse(gates(q)["rerank"])
        f["rerank_ci"][0] = .1
        self.assertTrue(all(gates(q).values()))
