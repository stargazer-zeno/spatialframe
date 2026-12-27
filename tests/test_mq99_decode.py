"""Offline MQ99 layout, response, grouping and budget validation on toy data.

python -B -m unittest discover -s tests -p 'test_mq99*.py' -v
Fixtures deliberately contain no original questions, labels or model files.
"""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq99_design import specs, decode, control
from mq99_capture import pilot_start, batch_size, validate
from mq99_decode import independent, convert
from mq99_score import criterion, sensitivity, stability, summarize
from mq99_wire import token_key


def row(h, i=0, p="hand"):
    return dict(question=f"Which {p} is moving?", xy=[[4, 3], [27, 5]] if h else [],
                h=h, part=p, i=i, group=i, linked=i//2)


def fixture(r, task, votes, pilot=None):
    jobs = specs(r)
    logits = [[0., float(votes[k % 2]*(1 if k % 4 < 2 else -1))] for k in range(8)]
    checks = []
    if pilot is not None:
        a = pilot_start(pilot)
        checks = [dict(at=j, single=0., batch=0., sign_changed=False,
                       native_ab=logits[j][:]) for j in (a, a+1)]
    return dict(task=task, i=r["i"], keys=[x[0] for x in jobs], logits=logits,
                batches=8//batch_size(task["length"]), checks=checks)


class Mapping(unittest.TestCase):
    def test_crossed(self):
        for h, p in product((-1, 1), ("hand", "foot", "leg")):
            r = row(h, p=p)
            jobs = specs(r)
            for swap in range(2):
                prompts = [v[1] for _, s, v in jobs if s == swap]
                self.assertEqual(len(set(t.split("A. ")[0] for t in prompts)), 1)
                self.assertEqual({t.split("\n")[-2] for t in prompts},
                                 {"A. Left", "A. Right", "A. Red", "A. Blue"})
                left = "Red" if (h == 1) != bool(swap) else "Blue"
                self.assertEqual(prompts[0].split("\n")[-2], "A. "+left)
                self.assertIn(left+" marks the person's left "+p, prompts[1])

    def test_invalid(self):
        for r in (row(0), row(2), row(1, p="bad"), dict(row(1), xy=[[2, 2], [2, 2]])):
            with self.assertRaises(ValueError):
                specs(r)

    def test_equivalent_encoding(self):
        for h, a, b in product((-1, 1), (-3., 0., 2.), (-2., 0., 3.)):
            r = row(h)
            z = control(r, specs(r), [a, b])
            self.assertEqual(z["vote"], [np.sign(h*(a-b))]*2)
            self.assertEqual(z["margin"][0], [[h*a]*2, [-h*b]*2])

    def test_recompute(self):
        for h in (-1, 1):
            r = row(h)
            jobs = specs(r)
            z = np.arange(16).reshape(8, 2)**2
            np.testing.assert_array_equal(independent(r, jobs, z), decode(jobs, z)["margin"])
            k, s, (name, text, xy, paint) = jobs[0]
            jobs[0] = k, s, (name, text.replace("person's", "wrong"), xy, paint)
            with self.assertRaises(ValueError):
                independent(r, jobs, z)

    def test_bad_shape_order_scores(self):
        j = specs(row(1))
        for jobs, data in ((j, [[1, 2]]), (j, [[np.inf, 0]]*8), (j[::-1], [[0, 0]]*8)):
            with self.assertRaises(ValueError):
                decode(jobs, data)

    def test_tie(self):
        self.assertEqual(decode(specs(row(1)), [[0, 1]]*8)["vote"], [0, 0])

    def test_matches_only_two_tokens(self):
        ids = [[1, 2, 3, 4], [1, 5, 3, 6]]*4
        self.assertNotEqual(token_key(ids), token_key(ids[::-1]))
        with self.assertRaises(ValueError):
            token_key([[1, 2, 3, 4]]*8)


class Capture(unittest.TestCase):
    def setUp(self):
        self.rows = [row(1), row(0, 1), row(-1, 2)]
        self.tasks = {0:dict(j=0, length=3000), 2:dict(j=2, length=700)}
        self.old = [dict(i=i, pred=dict(D=-1)) for i in range(3)]
        self.data = [fixture(self.rows[j], t, (1, -1)) for j, t in self.tasks.items()]
        self.small = [fixture(self.rows[0], self.tasks[0], (1, -1), 0)]

    def run_case(self):
        return convert(self.rows, self.tasks, [0], self.old, self.small, self.data)

    def test_replay_with_shared_fallback(self):
        results, drift = self.run_case()
        self.assertEqual(drift, 0.)
        self.assertEqual([r["vote"] for r in results], [[1, -1], [-1, -1], [1, -1]])

    def test_round_robin_checks(self):
        self.assertEqual([pilot_start(i) for i in range(7)], [0, 2, 4, 6, 0, 2, 4])
        for i in range(7):
            d = fixture(self.rows[0], self.tasks[0], (1, -1), i)
            validate(d, self.rows[0], self.tasks[0], i)
            with self.assertRaises(ValueError):
                validate(d, self.rows[0], self.tasks[0], i+1)

    def test_drift(self):
        self.data[0]["logits"][7][1] += .5
        with self.assertRaises(ValueError):
            self.run_case()

    def test_missing(self):
        self.data.pop()
        with self.assertRaises(ValueError):
            self.run_case()

    def test_budget_and_order(self):
        self.assertEqual([batch_size(j) for j in (3440, 2049, 2048, 400)], [4, 4, 8, 8])
        for k, bad in (("batches", 3), ("i", 1), ("keys", ["X00"]*8)):
            with self.assertRaises(ValueError):
                validate(dict(self.data[0], **{k:bad}), self.rows[0], self.tasks[0])


class Statistics(unittest.TestCase):
    def test_gate(self):
        z = dict(n=609, net=31, lower_positive=True, min_drop_net=1)
        v = {k:dict(net=1) for k in ("red_first", "blue_first", "A_left", "A_right")}
        self.assertTrue(criterion(z, v)["retain_for_identification"])
        for k, a in (("net", 30), ("lower_positive", False), ("min_drop_net", 0)):
            self.assertFalse(criterion(dict(z, **{k:a}), v)["retain_for_identification"])
        for k in v:
            self.assertFalse(criterion(z, dict(v, **{k:dict(net=0)}))["retain_for_identification"])

    def test_boundary(self):
        lim = sensitivity(np.array([[.25, -.25], [3, -3.]]), np.ones(2))
        self.assertEqual(lim["0.125"]["net"], [1, 2])
        self.assertEqual(lim["0.25"]["net"], [0, 2])

    def test_opposite_paints(self):
        v = np.array([[[1, -1], [-1, 1]], [[1, 1], [1, 1]], [[1, 0], [1, 0]]])
        s = stability(v*[1, -1], v)
        self.assertEqual(s["all_four"], 1)
        self.assertEqual(s["paint_at_fixed_A"]["opposite"], [1, 1])
        self.assertEqual(s["option_at_fixed_paint"]["any_tie"], [1, 1])

    def test_full_denominator(self):
        rows, results = [], []
        for j in range(12):
            r = row((1 if j % 2 else -1) if j < 9 else 0, j, ("hand", "foot", "leg")[j%3])
            rows.append(r)
            if r["xy"]:
                raw = fixture(r, dict(length=3000), (1, -1))
                results.append(dict(i=j, **decode(specs(r), raw["logits"])))
            else:
                results.append(dict(i=j, vote=[0, 0]))
        report = summarize(rows, results, np.ones(12), np.zeros(12))
        p = report["primary"]
        self.assertEqual((p["n"], p["groups"], p["net"], p["pp"]), (12, 6, 9, 75.))
        self.assertEqual(p["changes"], 9)
        wrong = deepcopy(results)
        wrong[-1]["vote"] = [1, 1]
        with self.assertRaises(ValueError):
            summarize(rows, wrong, np.ones(12), np.zeros(12))


if __name__ == "__main__":
    unittest.main()
