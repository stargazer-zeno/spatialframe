"""Synthetic MQ40 checks. Run unittest discover -s tests -p 'test_mq40*.py'."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq40_split import bins, masks, linear, joint, experiment, REPEATS
from mq40_score import combine
from mq40_prior import concordance, replay
from mq34_joint import decide, METHODS


class Transfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(91)
        self.x = rng.normal(size=(64, 2, 6))
        self.y = rng.choice([-1, 1], 64)
        self.f = np.repeat(np.arange(4), 16)
        self.hit = np.arange(64) % 2 == 0
        self.h = np.tile([1, -1, 1, -1, 0, 0, -1, 1], 8)
        self.use = ~self.hit
        self.ids = np.arange(64)
        u = rng.normal(size=(64, 2))
        u[self.h == 0] = 0
        self.marker = self.ids, rng.normal(size=(64, 2)), u, self.h

    def test_words(self):
        r = bins(["Woman holding", "HOLDER MAN", "Held.", "human"])
        self.assertEqual(r["hold"].tolist(), [True, False, True, False])
        self.assertEqual(r["role"].tolist(), [True, True, False, False])

    def test_block_component_and_match(self):
        g = self.ids.copy()
        g[1] = g[0]
        pool = masks(self.hit, g, self.f, self.h != 0, 0)
        self.assertFalse(pool[0, 1])
        self.assertEqual(len(pool), REPEATS+1)
        for fold in range(4):
            for status in (True, False):
                n = pool[:, (self.f == fold) & ((self.h != 0) == status)].sum(1)
                self.assertEqual(len(set(n)), 1)
        with self.assertRaises(ValueError):
            masks(self.hit, g*0, self.f, self.h != 0, 0)

    def train(self, y):
        scores, _ = linear(self.x, y, self.f, self.use, self.ids)
        pred, pars = joint(scores, y, self.f, self.use, self.marker)
        return scores, pred, pars

    def test_fold_exclusion(self):
        y = self.y.copy()
        y[self.f == 1] *= -1
        _, a, _ = self.train(self.y)
        scores, b, _ = self.train(y)
        np.testing.assert_array_equal(a[:, self.f == 1], b[:, self.f == 1])
        changed = self.y.copy()
        changed[self.hit] *= -1
        _, other, _ = self.train(changed)
        np.testing.assert_array_equal(a, other)
        y[self.f == 2] *= -1
        later = self.train(y)[0]
        np.testing.assert_array_equal(scores[1, 2], later[1, 2])

    def test_scalar_replay(self):
        scores, pred, pars = self.train(self.y)
        held = np.stack([scores[k,][i] for i, k in enumerate(self.f)])
        scalar = decide(held, *self.marker[1:], self.f, pars)
        np.testing.assert_array_equal(pred, np.stack([scalar[k] for k in METHODS]))
        self.assertTrue((pred[:, self.h == 0] == pred[:1, self.h == 0]).all())

    def test_assembly(self):
        result = {}
        for b in (0, 1):
            target = self.hit == b
            pool = masks(target, self.ids, self.f, self.h != 0, b)
            pred, _ = experiment(self.x, self.y, self.f, pool, self.marker, target)
            result.update({f"hold{b}_{k}": v for k, v in pred.items()})
        d = combine(result, "hold", self.hit, self.h)
        self.assertEqual(d["XX"].shape, (1, 5, 64, 4))
        result["hold1_RR"][0, 1, 2] = 3
        with self.assertRaises(ValueError):
            combine(result, "hold", self.hit, self.h)

    def test_prior(self):
        scores, w = linear(self.x, self.y, self.f, self.use, self.ids)
        pars = {"base0_"+k: v for k, v in w.items()}
        s, m = replay(self.x, self.f, self.y, self.use[None], pars, self.ids)
        for i, k in enumerate(self.f):
            self.assertAlmostEqual(s[0, i], scores[k,][i].mean())
            self.assertAlmostEqual(m[0, i], self.y[self.use & (self.f != k)].mean())
        pars["base0_omit0"][-1] += 1
        with self.assertRaises(ValueError):
            replay(self.x, self.f, self.y, self.use[None], pars, self.ids)

    def test_auc(self):
        y = np.array([-1, 1, -1, 1, 1])
        z = np.array([0, 1, 10, 10, -100])
        f = np.array([0, 0, 1, 1, 2])
        self.assertEqual(concordance(z, y, f), (.75, 2))
