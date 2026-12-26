"""Synthetic checks for MQ25 order, nested folds, leakage and decomposition.

Run python -B -m unittest discover -s tests -p 'test_mq25*.py' -v.
No real examples, hidden vectors, pose records or weights are needed.
"""
from itertools import permutations
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq16_order import train_views
from mq25_data import encode
from mq25_heads import affine, apply, polynomial, reshuffle, decompose, first_layer, project
from mq25_stack import basis, calibrate, infer, extend, solve
from mq25_fit import nested, predict, verify_split
from mq25_score import rates, factors, gate, BASES, CONTROLS
from mq25_diagnose import rank


class Signs(unittest.TestCase):
    def test_truth_table(self):
        bits = np.array([0, 0, 1, 1])
        left = np.array([0, 1, 0, 1])
        tag = encode(np.repeat((2*bits-1)[:, None], 2, 1), left)
        np.testing.assert_array_equal(tag.prod(1), 2*(bits ^ left)-1)
        np.testing.assert_array_equal(tag[:, 1], 1-2*left)

    def test_average_margin(self):
        z = encode(np.array([[1., -2.], [0., 0.], [-2., 4.]]), np.ones(3, int))
        np.testing.assert_array_equal(z[:, 0], [-1, -1, 1])

    def test_missing_label_is_never_a_teacher(self):
        with self.assertRaises(ValueError):
            encode(np.array([[1., 2.]]), np.array([-1]))

    def test_both_orders_and_imbalance(self):
        r = rates(np.array([[1, 1], [1, 1], [1, -1]]), np.array([1, 1, -1]))
        self.assertEqual((r["both"], r["balanced"], r["changed"]), (2, .5, 1))

    def test_errors_can_cancel(self):
        obs = np.array([[1, -1], [-1, 1], [1, 1]])
        x = np.repeat(obs[:, None, :], 2, 1)
        x[0] *= -1
        x[1, 1] *= -1
        counts = factors(x, obs)
        self.assertEqual(counts["composed"]["both"], 3)
        self.assertEqual((counts["both_steps"], counts["two_wrong"], counts["one_each"]), (1, 1, 1))

    def test_ranking_does_not_mix_folds(self):
        score = np.array([[1., 1.], [0, 0], [4., 3.], [4., 4.]])
        r = rank(score, np.array([1, -1, 1, -1]), [np.array([0, 0, 1, 1])])
        self.assertEqual((r["pairs"], r["rates"]), (2, [.75, .5]))


class Algebra(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(17)
        self.x = g.normal(size=(12, 2, 7))
        self.y = g.choice([-1., 1.], size=12)
        self.ab = g.choice([-1, 1], size=(12, 2))

    def test_same_dual_as_mq16(self):
        x = self.x
        w, b = train_views(x[:, 0], x[:, 1], self.y)
        np.testing.assert_allclose(affine(x, self.y[:, None])[:, 0], np.r_[w, b], atol=1e-12)

    def test_common_linear_map(self):
        h = apply(self.x[:, 1], affine(self.x, np.eye(12)))
        np.testing.assert_allclose(h.sum(1), 1.)
        np.testing.assert_allclose(h@self.ab, apply(self.x[:, 1], affine(self.x, self.ab)), atol=1e-12)

    def test_odd_rotation(self):
        x = self.x[:, ::-1]
        np.testing.assert_allclose(affine(x, self.ab, True), -affine(self.x, self.ab, True), atol=1e-12)

    def test_kernel_against_explicit_second_order(self):
        x = self.x
        avg = x.mean(1)
        z = (x.reshape(24, 7)-avg.mean(0))/np.sqrt(np.sum((avg-avg.mean(0))**2)/12)
        expand = np.concatenate([np.sqrt(2)*z, (z[:, :, None]*z[:, None, :]).reshape(24, -1)], axis=1)
        centered = expand-expand.mean(0)
        coef = np.linalg.solve(centered.T@centered+2*np.eye(centered.shape[1]),
                               centered.T@np.repeat(self.y-self.y.mean(), 2))
        np.testing.assert_allclose(polynomial(x, self.y, x).ravel(),
                                   centered@coef+self.y.mean(), atol=1e-12)

    def test_shuffle_is_joint_and_composition_fixed(self):
        a = reshuffle(self.ab, (0, 2, 3), 7)
        np.testing.assert_array_equal(a, reshuffle(self.ab, (0, 2, 3), 7))
        self.assertTrue((a[1:] != self.ab).any())
        for p in a:
            self.assertEqual(sorted(map(tuple, self.ab)), sorted(map(tuple, p)))
            np.testing.assert_array_equal(p.prod(1), self.ab.prod(1))

    def test_conditional_null_enumeration(self):
        tags = np.array([[1, 1], [1, 1], [-1, -1], [-1, 1], [1, -1]])
        h = np.array([[-.1, .2, .4, .2, .3], [.8, -.1, .0, .3, .0]])
        p, m, expected = decompose(h, tags)
        np.testing.assert_allclose(p-m, (h*h)@tags.prod(1), atol=1e-13)
        outcomes = [(h@tags[list(i+j)]).prod(1)
                    for i in permutations(range(3)) for j in permutations((3, 4))]
        np.testing.assert_allclose(expected, np.mean(outcomes, axis=0), atol=1e-13)

    def test_null_for_singletons(self):
        h = np.array([[.2, .8]])
        ab = np.array([[1, 1], [-1, 1]])
        np.testing.assert_allclose(decompose(h, ab)[-1], (h@ab).prod(1))

    def test_interaction_versus_unrestricted(self):
        x = self.x[:, 0, :4]
        t = self.x[:, 1, 0]
        for y in (self.y, -self.y):
            m, free, _ = extend(x, y, t, solve(x, y))
            np.testing.assert_allclose(free, solve(np.column_stack([x, t]), y), atol=1e-12)
            self.assertGreaterEqual(m[-1], 0)

    def test_degenerate_signal(self):
        x = self.x[:, 0, :3]
        c = solve(x, self.y)
        fit, _, power = extend(x, self.y, x[:, 1]*2, c)
        self.assertLess(power, 1e-12)
        np.testing.assert_array_equal(fit, np.r_[c, 0.])

    def test_order_reversal_does_not_change_prediction(self):
        g = np.random.default_rng(42)
        shared = g.normal(size=(60, 6))
        parts = g.normal(size=(60, 2))
        y = g.choice([-1, 1], size=60)
        a = calibrate(shared, parts, y)[0]
        b = calibrate(shared, -parts, y)[0]
        np.testing.assert_allclose(infer(shared, parts, a)["product"],
                                   infer(shared, -parts, b)["product"], atol=1e-10)

    def test_predictions_are_row_separable(self):
        heads = first_layer(self.x, self.y, np.ones(12, bool), self.ab, (0, 1))
        x = self.x[:, 0]
        a = project(x, heads)
        b = project(x[[4]], heads)
        for q, r in zip(a, b):
            np.testing.assert_allclose(q[[4]], r, atol=1e-12)

    def test_one_column_cannot_convey_new_information(self):
        data = np.arange(60).reshape(10, 6)
        uv = np.array([[i, -1] for i in range(10)])
        b = basis(data, uv)["base"]
        self.assertLess(np.linalg.norm(b@solve(b, uv.prod(1))-uv.prod(1)), 1e-10)


class Partition(unittest.TestCase):
    def test_never_split_inputs(self):
        idx = [dict(group=1), dict(group=2)]
        for question, sha in ((1, 2), (2, 1)):
            with self.assertRaises(ValueError):
                verify_split([dict(question=1, sha=1), dict(question=question, sha=sha)], idx, [0, 1])
        with self.assertRaises(ValueError):
            verify_split([dict(question=1, sha=1), dict(question=2, sha=2)], idx[:1]*2, [0, 1])

    def test_held_labels_cannot_influence_inner_or_outer(self):
        g = np.random.default_rng(901)
        n = 48
        x = g.normal(size=(n, 2, 5))
        folds = np.arange(n)%4
        held = folds == 1
        y = g.choice([-1, 1], size=n)
        hand = np.ones(n, bool)
        tags = g.choice([-1, 1], size=(n, 2))
        roll = g.normal(size=(n, 5))
        text = g.normal(size=(n, 5))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            def run(k):
                dest = folder/str(k)
                dest.mkdir()
                nested(x, y, hand, tags, folds, roll, text, dest)
                with np.load(dest/"pred.npz", allow_pickle=False) as pred:
                    return {name: pred[name][held] for name in pred}
            a = run(0)
            y[held] *= -1
            tags[held] = 0
            b = run(1)
            for name in a:
                np.testing.assert_array_equal(a[name], b[name])
            with np.load(folder/"0/fold1.npz", allow_pickle=False) as params:
                q = x[held][0, 1]
                np.testing.assert_allclose(predict(q, params)["product"][0], a["product"][0, 1],
                                           atol=1e-10)

    def test_mechanism_must_pass(self):
        arms = {k: dict(both=10, four=3) for k in ("product", *BASES, *CONTROLS)}
        deltas = {k: dict(delta_pp=4, ci_pp=[.01, 8]) for k in BASES}
        diag = dict(action=dict(balanced=.55), identity=dict(balanced=.6, levels=[{}, dict(n=8, both=4)]))
        ref = dict(total=dict(p95=9))
        self.assertTrue(gate(arms, deltas, diag, ref)["passed"])
        diag["identity"]["levels"][1]["both"] = 3
        self.assertFalse(gate(arms, deltas, diag, ref)["passed"])


if __name__ == "__main__":
    unittest.main()
