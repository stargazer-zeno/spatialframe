"""Synthetic MQ54 intervention and inference checks. No model or archive needed.

python -B -m unittest discover -s tests -p 'test_mq54*.py' -v
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq46_pairs import compare
from mq54_capture import design, check, RESERVE
from mq54_overlap import table
from mq54_score import predict, margins, gate, intervals, section
from mq54_verify import single
from mq54_bridge import bridge
from mq54_chart import chart

PHOTO = [[12., 14.], [50., 22.]]
ITEM = {"question": "Which foot is off the ground?", "options": ["A. Left", "B. Right"]}
OTHER = "Which foot touches the ball?"


class Intervention(unittest.TestCase):
    def test_controls(self):
        q, w, n, echo = design(ITEM, "foot", PHOTO, OTHER)
        for j in range(4):
            self.assertEqual(q[j][2:], w[j][2:])
            self.assertEqual(n[j][2:], w[j][2:])
            self.assertEqual(w[j][1], q[j][1].replace(ITEM["question"], OTHER))
            self.assertIn("Which foot?", n[j][1])
            self.assertNotIn("ground", n[j][1])
            self.assertIsNone(echo[j][2])
            self.assertEqual(echo[j][1].count(OTHER if j > 1 else ITEM["question"]), 2)
        self.assertIn("A. Right", q[1][1])
        self.assertIn("A. Left", q[0][1])
        self.assertEqual(q[2][3], 0)
        self.assertEqual(q[3][3], 1)
        self.assertNotIn("A. Left", q[2][1])

    def test_no_donor(self):
        q, w, _, e = design(ITEM, "foot", PHOTO, ITEM["question"])
        self.assertEqual(q, w)
        self.assertEqual(e[:2], e[2:])

    def test_missing_pair(self):
        with self.assertRaises(ValueError):
            design(ITEM, "foot", [], OTHER)
        with self.assertRaises(ValueError):
            design(ITEM, "foot", PHOTO[::-1], OTHER)

    def test_replay_guard(self):
        sample = dict(i=9, stamp="a", scores=np.zeros((4, 4, 10)),
                      tokens=np.full((4, 4), 10), free=RESERVE)
        job = [(9, {}, [], "a")]
        self.assertEqual(check([sample], job).shape, (1, 4, 4, 10))
        for change in [dict(i=1), dict(stamp="b"), dict(free=RESERVE-1),
                       dict(tokens=np.full((4, 4), 0)), dict(scores=np.full((4, 4, 10), np.nan))]:
            with self.assertRaises(ValueError):
                check([sample | change], job)


class Scores(unittest.TestCase):
    def test_orientations(self):
        values = np.zeros((1, 4, 4, 10))
        values[0, 0, 0, 1] = 5
        values[0, 0, 1, 0] = 3
        values[0, 0, 2, 8:10] = 6
        values[0, 0, 3, 6:8] = 4
        values[0, 3, 1, 1] = 2
        values[0, 3, 2, 1] = 4
        h, e, a = margins(values)
        np.testing.assert_equal(h, [[4, 0, 0]])
        np.testing.assert_equal(e, [[-1, 2]])
        np.testing.assert_allclose(a[0, 0], [6, 4])

    def test_pose_and_fallback(self):
        s = np.zeros((2, 4, 4, 10))
        s[:, 0, 2, 8:10] = 2
        s[:, 2, 2, 8:10] = 5
        h = np.array([-1, 0, 1])
        co = np.tile([1, 0, .5, 0], (3, 1))
        pred = predict(s, h, co, np.array([1, -1, 1]))
        for v in pred.values():
            self.assertTrue(np.all(v[1] == -1))
        np.testing.assert_equal(pred["B"][:, 0], [-1, -1, 1])
        np.testing.assert_equal(pred["centered"][:, 0], [1, -1, -1])
        np.testing.assert_equal(pred["pose"][:, 0], [-1, -1, 1])
        np.testing.assert_equal(pred["H"][:, 0], [0, -1, 0])

    def test_independent_logits(self):
        rng = np.random.default_rng(1135)
        groups = design(ITEM, "foot", PHOTO, OTHER)
        s = rng.normal(size=(10, 4, 4, 10))
        coeff = rng.normal(size=(10, 4))
        h = np.tile([-1, 1], 5)
        pred = predict(s, h, coeff, np.ones(10))
        for i in range(10):
            x = single(groups, s[i], h[i], coeff[i])
            for k in x:
                np.testing.assert_equal(x[k], pred[k][i])

    def test_centering_cancels_common_shift(self):
        rng = np.random.default_rng(139)
        s = rng.normal(size=(8, 4, 4, 10))
        v = np.ones(8)
        w = rng.normal(size=(8, 4))
        a = predict(s, v, w, v)
        s[:, :3, 2, 6:8] += 500
        b = predict(s, v, w, v)
        self.assertTrue((a["B"] != b["B"]).any())
        np.testing.assert_equal(a["centered"], b["centered"])


class Estimates(unittest.TestCase):
    def test_paired_contrast(self):
        group = np.arange(6)
        linked = np.array([0, 0, 2, 2, 2, 3])
        delta = {"x": np.array([2., -1, 0, 1, -2, 2]), "z": np.array([1., -1, 0, 0, -1, 0])}
        results = intervals(delta, group, linked)
        for k in delta:
            np.testing.assert_allclose(results[k]["ci"], compare(delta[k], linked)["ci"])
            np.testing.assert_allclose(results[k]["original_ci"], compare(delta[k], group)["ci"])
        self.assertEqual(results["x"]["linked"], 3)

    def test_historical_H_is_separate(self):
        use = np.array([True, True, True, False])
        trained = np.array([-1, 1, -1, 1])
        raw = np.array([1, -1, 1, 1])
        pred = {k: np.stack([raw, trained], axis=1) for k in ("H", "B", "raw", "E")}
        group = np.arange(len(use))
        r = bridge(raw, raw, trained, raw, pred, raw, group, group, use)
        self.assertEqual(r["trained_vs_current"]["different"], 3)
        self.assertEqual(r["native48_vs_current"]["different"], 0)
        self.assertEqual(r["contrasts"]["raw_minus_H"]["pp"], 0)
        self.assertEqual(r["contrasts"]["raw_vs_trained"]["pp"], 75)

    def test_out_of_range_interval(self):
        data = {"pp": 2., "ci": [1., 3.]}
        v = {"subsets": {"all": {"effects": {"interaction_H": data, "interaction_E": data}}}}
        self.assertIn("+2.00", chart({"q4": v, "q8": v}))
        data["ci"] = [1., 30.]
        with self.assertRaises(ValueError):
            chart({"q4": v, "q8": v})

    def test_overlap_alignment(self):
        a = np.array([True, True, False, False, True])
        b = np.array([True, False, True, False, True])
        self.assertEqual(table(a, b), dict(both=2, first=1, second=1, neither=1))
        with self.assertRaises(ValueError):
            table(a, b[::-1][:-1])

    def test_joint_gate(self):
        h = np.arange(5)
        pred = {"B": np.tile([1, -1, -1], (5, 1)), "H": np.tile([-1, 1, -1], (5, 1)),
                "E": np.tile([-1, -1], (5, 1)), "raw": np.tile([-1, 1, 1], (5, 1)),
                "pose": np.ones((5, 1)), "centered": np.ones((5, 2))}
        report = section(pred, np.ones(5), h, h, h >= 0)
        self.assertEqual(report["effects"]["interaction_H"]["pp"], 200)
        self.assertTrue(gate({"all": report, "exact": report}))
        report["effects"]["interaction_E"]["ci"][0] = 0
        self.assertFalse(gate({"all": report, "exact": report}))
        report["effects"]["interaction_E"]["ci"][0] = 1
        report["correct"]["B"][2] = 5
        self.assertFalse(gate({"all": report, "exact": report}))


if __name__ == "__main__":
    unittest.main()
