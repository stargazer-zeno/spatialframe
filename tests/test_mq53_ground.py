"""Synthetic MQ53 guards. Run unittest discover -s tests -p 'test_mq53*.py'."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq8_data import dump
from mq46_pairs import compare
from mq52_readout import cross_fit, solve
from mq53_verify import independent, replace, check_pairs
from mq53_inputs import prompts, choose
from mq53_vision import guard, check, MIB
from mq53_fit import join_donors
from mq53_score import rates, pair_report, passed, region, validate, METHODS


class Inputs(unittest.TestCase):
    def test_anchor_independent(self):
        q = [1, 2, 3]
        same = prompts(q, [5, 6, 7], 0)
        short = prompts(q, [4], 0)
        absent = prompts(q, None, 0)
        for i in (0, 1, 3):
            self.assertEqual(same[i], short[i])
            self.assertEqual(same[i], absent[i])
        self.assertEqual(short[2][0], [4, 0, 0])
        self.assertEqual(absent[2], absent[0])
        with self.assertRaises(ValueError):
            prompts(q, [1, 2, 3, 4], 0)

    def test_donor_isolation(self):
        rows = ["Which hand", "which hand?", "third", "fourth", "fifth", "sixth",
                "seventh", "eighth", "ninth", "tenth"]
        info = [("hand", 1)]*10
        info[2], info[3] = ("leg", 1), ("hand", 0)
        size = [3]*6+[4, 1, 2, 2]
        bank = {i: dict(question=q, original=[i]*size[i], photo={"sha": i if i != 5 else 0})
                for i, q in enumerate(rows)}
        group = [0, 1, 2, 3, 0, 5, 6, 7, 8, 9]
        self.assertEqual(choose(0, bank, info, group), 8)
        self.assertIsNone(choose(0, {i: bank[i] for i in range(7)}, info, group))

    def test_connected_donors(self):
        ids = np.arange(6)
        c = np.array([1, 2, 2, 3, 4, 5])
        rows = [dict(uv=[1], donor=j, fold=0) for j in (1, 0, 3, 2, None, None)]
        links = join_donors(c, ids, rows)
        self.assertEqual(len(set(links[:4])), 1)
        self.assertEqual(len(set(links)), 3)
        rows[0]["fold"] = 1
        with self.assertRaises(ValueError):
            join_donors(c, ids, rows)

    def test_free_memory(self):
        x = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=lambda: (12*MIB, 90*MIB)))
        self.assertEqual(guard(x, 12), 12)
        with self.assertRaises(ValueError):
            guard(x, 13)

    def test_pilot_failure_checks(self):
        table = np.zeros((14, 4, 2, 2))
        table[:, 0, 1, 0] = 2
        table[:, 2, 1, 1] = 3
        rows = [dict(pilot=True, match="exact") for _ in range(14)]
        self.assertEqual(check(table, rows, .05)["gate"]["joint"], 14)
        with self.assertRaises(ValueError):
            check(table, rows, .0501)
        rows[0]["match"] = "missing"
        with self.assertRaises(ValueError):
            check(table, rows, 0)
        table[0, 2] = table[0, 0]
        self.assertEqual(check(table, rows, 0)["gate"]["joint"], 13)
        table[4, 3, 1, 0] = 1
        with self.assertRaises(ValueError):
            check(table, rows, 0)


class Evaluation(unittest.TestCase):
    def test_synchronized_resampling(self):
        a = np.array([True, True, False, False, True])
        b = np.array([True, False, True, True, False])
        g = np.array([0, 1, 2, 2, 2])
        got = rates({k: a if k == "response" else b for k in METHODS}, g)
        old = compare(a.astype(float)-b, g)
        self.assertEqual(got["gaps"]["wrong"]["pp"], old["pp"])
        np.testing.assert_allclose(got["gaps"]["wrong"]["ci"], old["ci"])

    def test_macro_does_not_overweight_long_prompts(self):
        edges = np.array([[0, 1, 7], [0, 2, 7], [1, 2, 7], [3, 4, 8]])
        hits = {k: np.array([1, 1, 1, 0, 0], bool) for k in METHODS}
        group = np.array([0, 0, 0, 1, 1])
        self.assertEqual(pair_report(edges, hits, group)["rates"]["response"], .5)
        group[-1] = 5
        with self.assertRaises(ValueError):
            pair_report(edges, hits, group)

    def test_gate_strict(self):
        d = dict(gaps=dict(BBh=dict(pp=.01), wrong=dict(ci=[0., 5.])))
        self.assertFalse(passed(d))
        d["gaps"]["wrong"]["ci"][0] = .01
        self.assertTrue(passed(d))
        d["gaps"]["BBh"]["pp"] = 0.
        self.assertFalse(passed(d))

    def test_independent_primal(self):
        rng = np.random.default_rng(7)
        y = rng.choice([-1, 1], 16)
        for width in (2, 64):
            x = rng.normal(size=(16, width))
            np.testing.assert_allclose(independent(x, y), solve(x, y)[0], rtol=1e-8, atol=1e-10)

    def test_fixed_head(self):
        groups = np.arange(4)
        x = replace(np.array([1, 1, -1, 0]), np.array([1, -1, 1, 0]),
                    np.ones(4), groups, groups//2)
        self.assertEqual([x[k] for k in ("both", "true_only", "other_only", "neither")], [1]*4)
        self.assertEqual(x["changed"], 2)
        self.assertEqual(x["pp"], 0)

    def test_pair_check(self):
        pub = [dict(question="a", options=["A", "B"], sha=i) for i in range(3)]
        idx = [dict(part="hand", group=i) for i in range(3)]
        y = np.array([1, -1, -1])
        pred = {k: y for k in METHODS}
        ref = {k: dict(rates={m: 1. for m in METHODS}, pairs=j, n=1)
               for k, j in (("change", 2), ("keep", 1))}
        check_pairs(pub, idx, np.arange(3), y, pred, ref)
        ref["keep"]["pairs"] = 2
        with self.assertRaises(ValueError):
            check_pairs(pub, idx, np.arange(3), y, pred, ref)

    def test_no_audit_only_scoring(self):
        with tempfile.TemporaryDirectory() as path:
            dump(Path(path)/"seal.json", dict(training=False))
            with self.assertRaises(ValueError):
                validate(Path(path))

    def test_four_fold_synthetic_signal(self):
        rng = np.random.default_rng(37)
        y = rng.choice([-1, 1], 32)
        order = np.tile([1, -1, 1, -1, 1, -1, 0, 0], 4)
        active = np.flatnonzero(order)
        # Exact shared nuisance cancels, planted local response changes with slot.
        x = rng.normal(size=(24, 4, 2, 4))
        x[:, 0] = x[:, 1]
        x[:, 0, 1, 0] += (order*y)[active]
        xy = rng.uniform(size=(24, 2, 2))
        fold, groups = np.arange(32)//8, np.arange(32)
        pred, _ = cross_fit(x, xy, order, y, -y, fold, groups, active)
        pred.update(H=-y, BBh=-y)
        report = region(pred, y, groups)
        self.assertEqual(report["correct"]["response"], 24)
        self.assertEqual(report["gaps"]["BBh"]["gained"], 24)
        self.assertEqual(report["gaps"]["BBh"]["hurt"], 0)
