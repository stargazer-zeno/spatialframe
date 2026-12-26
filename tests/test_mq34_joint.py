"""Synthetic MQ34 tests. Run unittest discover -s tests -p 'test_mq34*.py'."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq34_joint import decide, METHODS
from mq34_views import specifications, fingerprint, margins, render
from mq34_stats import score
from mq34_target import evidence, orientation, reconstruct


class Views(unittest.TestCase):
    def setUp(self):
        self.r = dict(question="Which foot is lifted?", options=["A. Left", "B. Right"])
        self.p = [[10, 10], [70, 10]]
        self.req, self.slots = specifications(self.r, "foot", dict(frame=self.p, question=[]))
        self.jobs = [(9, {}, self.req, self.slots)]
        self.rec = [dict(**fingerprint(9, s), scores=[0, 2, 0, 0, 0, 0, 0, 0, 3, 3]) for s in self.req]
        self.info = dict(subject_verified=False, fallback="H", marks={
            "frame": {"middle": dict(reason="ok", left_index=1)},
            "question": {"middle": dict(reason="missing")}})

    def test_duplicate_points(self):
        a, b = specifications(self.r, "foot", dict(frame=self.p, question=self.p))
        self.assertEqual((len(a), b), (4, {"frame": 0, "question": 0}))

    def test_distinct_points(self):
        a, b = specifications(self.r, "foot", dict(frame=self.p, question=[[1, 1], [3, 2]]))
        self.assertEqual((len(a), b["question"]), (6, 1))
        self.assertNotIn("Left", a[-1][1])

    def test_reversed(self):
        with self.assertRaises(ValueError):
            specifications(self.r, "foot", dict(frame=self.p[::-1]))

    def test_anonymous_swap(self):
        im = Image.new("RGB", (100, 100))
        a, b = (render(im, s) for s in self.req[2:])
        self.assertIsNone(im.getbbox())
        self.assertNotEqual(a.tobytes(), b.tobytes())

    def test_binding(self):
        result = evidence(self.jobs, self.rec, [self.info])
        a, u, h = result["frame"]
        np.testing.assert_allclose(a, [[2, -2]])
        np.testing.assert_allclose(u, [[3, -3]])
        self.assertEqual(h.tolist(), [-1])
        self.assertFalse(result["question"][1].any())
        self.assertFalse(result["question"][2].any())

    def test_broken_binding(self):
        for changed in (self.rec[:3], self.rec*2, self.rec[::-1],
                        [dict(self.rec[0], i=10), *self.rec[1:]],
                        [dict(self.rec[0], geometry_sha=""), *self.rec[1:]]):
            with self.assertRaises(ValueError):
                evidence(self.jobs, changed, [self.info])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            margins(self.req, self.slots, {s[0]: [np.nan]*10 for s in self.req})

    def test_no_identity_claim(self):
        with self.assertRaises(ValueError):
            orientation(dict(self.info, subject_verified=True), self.slots)
        with self.assertRaises(ValueError):
            orientation(self.info, dict(frame=0, question=1))

    @patch("mq34_target.lower", return_value=("smoke", []))
    def test_no_smoke_scoring(self, mock):
        with self.assertRaises(ValueError):
            reconstruct([None]*5, None, None, None, None, None)


class Decisions(unittest.TestCase):
    def setUp(self):
        w = {"M": [0, 1, 0], "BBh": [1, 0, 0, 0], "fixed": [0, 1, 0], "SA": [0, 1, 0]}
        self.weights = {f"fold{f}_{k}": np.tile(v, (4, 1)) for k, v in w.items() for f in range(4)}
        self.s = np.ones((3, 2))
        self.u = np.array([[4, -2], [4, -2], [0, 0]])
        self.h = np.array([1, -1, 0])
        self.f = np.array([0, 1, 2])

    def predict(self):
        return decide(self.s, self.s, self.u, self.h, self.f, self.weights)

    def test_sign_and_fallback(self):
        d = self.predict()
        self.assertEqual(d["M"][0].tolist(), [1, -1, 1, -1])
        np.testing.assert_array_equal(d["M"][1], -d["M"][0])
        self.assertTrue(all(np.all(d[k][2] == 1) for k in METHODS))

    def test_fold(self):
        before = self.predict()["M"]
        self.weights["fold1_M"] *= -1
        after = self.predict()["M"]
        self.assertEqual(np.flatnonzero((before != after).any(1)).tolist(), [1])

    def test_no_pair(self):
        self.u[2, 0] = 1
        with self.assertRaises(ValueError):
            self.predict()

    def test_statistics(self):
        d = dict(self.predict(), h=self.h)
        y, groups = np.ones(3), np.array([2, 2, 8])
        result = score(d, y, groups)
        self.assertEqual(result, score(d, y, groups))
        r = result["methods"]["M"]
        self.assertEqual((r["mean"], r["all"], r["first_axis"], r["second_axis"]), (2, 1, 0, 2))
        self.assertFalse(result["robust"])
        self.assertEqual(result["groups"], 2)

    def test_wrong_fallback(self):
        d = dict(self.predict(), h=self.h)
        d["SA"][2, 1] *= -1
        with self.assertRaises(ValueError):
            score(d, np.ones(3), np.arange(3))
