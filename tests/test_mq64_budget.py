"""Run unittest discover -s tests -p 'test_mq64*.py' for paired budget checks."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq64_data import first, original, color
from mq64_learn import project, fit, calibrate, estimate, schedule, risk, METHODS
from mq64_route import supplement, masks
from mq64_score import gate
from mq64_verify import refit


class Budget(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(907)
        self.x = self.rng.normal(size=(12, 2, 30))
        self.d = self.rng.normal(size=(12, 2))
        self.sha = np.array([f"photo{i}" for i in range(12)])
        self.j = np.arange(12) % 2
        self.model = fit(self.x, self.d)
        self.bank = calibrate(self.model, self.x, self.d)

    def test_variable_rows(self):
        x = self.rng.normal(size=(6, 4))
        jobs = [dict(reflect=False), dict(reflect=True)]
        rows = [dict(i=0, scores=[1, 2]), dict(i=1, scores=[3, 4, 5, 6])]
        a, b = original(rows, jobs, x)
        np.testing.assert_array_equal(a, x[:4].reshape(2, 2, 4))
        np.testing.assert_array_equal(b, [[1, 2], [3, 4]])
        with self.assertRaises(ValueError):
            original(rows, jobs, x[:-1])

    def test_color_shift(self):
        z = self.rng.normal(size=(8, 2, 10))
        np.testing.assert_allclose(color(z), color(z+1000.))
        np.testing.assert_allclose(color(z), -color(z[:, :, [0, 1, 2, 3, 4, 5, 8, 9, 6, 7]]))

    def test_null_rank(self):
        m = np.eye(3)
        v = np.zeros((4, 3))
        np.testing.assert_allclose(project(m, v), m)
        v[:, 1] = np.arange(4)
        np.testing.assert_allclose(project(m, v), np.diag([1., 0., 1.]))

    def test_constrained_solution(self):
        expected = refit(self.x, self.d)
        for k in expected:
            np.testing.assert_allclose(expected[k], self.model[k], atol=1e-10)
        np.testing.assert_allclose((self.x[:, 0]-self.x[:, 1]) @ self.model["P"], 0., atol=1e-9)
        self.assertGreater(np.linalg.norm(self.model["P"]), 1e-3)

    def test_swap(self):
        model = fit(self.x[:, ::-1], self.d[:, ::-1])
        for k in ("P", "G", "D"):
            np.testing.assert_allclose(model[k], self.model[k], atol=1e-10)

    def test_signal_shift(self):
        model = fit(self.x, self.d+10)
        s = estimate(self.model, self.x[:, 0], self.d[:, 0], self.j)
        t = estimate(model, self.x[:, 0], self.d[:, 0]+10, self.j)
        for k in "PBGDAY":
            np.testing.assert_allclose(s[k], t[k], atol=1e-10)

    def test_risk_tail_direction(self):
        e = np.tile([-2., -1., 0., 4.], (5, 1))
        np.testing.assert_array_equal(risk(np.array([1., -1., 0., 4., -3.]), e), [.25, .5, 1., .25, 0.])
        with self.assertRaises(ValueError):
            risk(np.array([.2]), e)

    def test_withheld_invariance(self):
        data = first(self.sha, self.x, self.d, self.j)
        plan = schedule(self.model, self.bank, **data)
        self.x[np.arange(12), 1-self.j] = np.nan
        self.d[np.arange(12), 1-self.j] = np.nan
        other = schedule(self.model, self.bank, **first(self.sha, self.x, self.d, self.j))
        for k, value in plan.items():
            np.testing.assert_array_equal(value, other[k])

    def test_no_unselected_queries(self):
        mask = np.arange(12) < 5
        called = []
        z = np.zeros(len(mask))
        def oracle(index, palette):
            np.testing.assert_array_equal(index, np.arange(5))
            np.testing.assert_array_equal(palette, 1-self.j[:5])
            called.append(1)
            return self.d[index, palette]
        s = supplement(z, self.d[np.arange(12), self.j], self.j, mask, oracle)
        np.testing.assert_array_equal(s, np.where(mask, (self.d[:, 0]-self.d[:, 1])/2, 0.))
        supplement(z, z, self.j, ~np.ones_like(mask), oracle)
        self.assertEqual(len(called), 1)

    def test_rank_integrity(self):
        plan = schedule(self.model, self.bank, **first(self.sha, self.x, self.d, self.j))
        plan["R_rank"][:] = 1
        with self.assertRaises(ValueError):
            masks(plan)

    def test_query_counts(self):
        n = 184
        plan = schedule(self.model, self.bank, x=self.rng.normal(size=(n, 30)),
                        d=np.ones(n), j=np.zeros(n, int), sha=np.arange(n)[::-1])
        queries = masks(plan)
        for k in METHODS:
            self.assertEqual(int(queries[k+"46"].sum()), 46)
            self.assertFalse(queries[k+"0"].any())
            self.assertTrue(queries[k+"184"].all())
        self.assertTrue(queries["R46"][-46:].all())

    def test_gate(self):
        rows = {k+"46": [205, 6] for k in METHODS}
        rows["P46"] = [205, 2]
        r = {k: dict(target=1. if k == "P" else 2.) for k in METHODS}
        v = dict(rows=rows, residual=r, gaps=dict(vs_F=dict(ci=[-2., 1.])))
        data = dict(hash=v, red=v, blue=v)
        self.assertTrue(all(gate(data).values()))
        rows["R46"] = [206, 2]
        self.assertFalse(gate(data)["strict"])
        self.assertFalse(gate(data)["accuracy"])
        v["gaps"]["vs_F"]["ci"][0] = -2.0001
        self.assertFalse(gate(data)["interval"])


if __name__ == "__main__":
    unittest.main()
