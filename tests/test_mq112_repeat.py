"""Checks for MQ112 sampling, masks, fixed-denominator inference and paired effects."""
import importlib.util
import sys
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq112_inputs import draw, controls, ARMS
from mq112_capture import render, rotate
from mq112_score import group_stats, mean_correct, metrics


class Replication(unittest.TestCase):
    def test_random_streams(self):
        seed = "abc"
        ids = np.arange(30)+5
        r = draw(ids, seed, "R")
        self.assertEqual(len(set(r)), 3)
        self.assertTrue(set(r).issubset(ids))
        np.testing.assert_equal(r, draw(ids, seed, "R"))
        self.assertFalse(np.array_equal(r, draw(ids, seed, "M")))
        with self.assertRaisesRegex(ValueError, "insufficient"):
            draw(ids[:2], seed, "M")

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "needs template matching")
    def test_layout(self):
        t = np.zeros((13, 31), bool)
        t[6, 5] = True
        c = np.zeros_like(t)
        c[4, 5] = True
        r = dict(points=[[0, 6], [30, 6]], sha="s", person=[4, 0, 15, 13],
                 dx=0, dy=-2, matches=16*13-1)
        z = controls(t, c, t, r)
        self.assertEqual(z["options"], 16*13-2)
        for k, v in z["moves"].items():
            self.assertLessEqual(5+v["dx"], 15)
            if k.startswith("M"):
                self.assertTrue(v["inside"])
                self.assertLessEqual(abs(v["shift"]-2/30), .1)
        r["matches"] -= 1
        with self.assertRaisesRegex(ValueError, "population"):
            controls(t, c, t, r)

    def test_crop_and_collision(self):
        t = np.zeros((5, 10), bool)
        t[2, 1] = True
        src = [(Image.new("RGB", (10, 5)), txt) for txt in ("red", "blue")]
        moves = {k: dict(dx=j, dy=0) for j, k in enumerate(ARMS[1:], 1)}
        arms = render(src, t, moves)
        self.assertEqual(arms["C"][0][0].getpixel((2, 2)), (128,)*3)
        self.assertEqual(arms["M3"][1][1], "blue")
        moves["C"]["dx"] = -2
        with self.assertRaisesRegex(ValueError, "crop"):
            render(src, t, moves)
        moves["C"]["dx"] = 0
        with self.assertRaisesRegex(ValueError, "collision"):
            render(src, t, moves)

    def test_rotation(self):
        self.assertEqual(rotate(11, False), ("B",))
        for col in zip(*(rotate(i) for i in range(8))):
            self.assertEqual(set(col), set(ARMS))

    def test_cluster_weights(self):
        s = group_stats([1, -1, -1], ["a", "b", "b"], 100)
        self.assertEqual(s["groups"], 2)
        self.assertEqual(s["macro"], 0)
        self.assertEqual(s["low_delete"], -2)
        self.assertAlmostEqual(s["mean"], -33.33333)

    def test_expected_is_not_vote(self):
        a = {k: np.array([0., 0.]) for k in ARMS}
        a["R2"][0] = a["R1"][0] = 1
        self.assertAlmostEqual(mean_correct(a)["R"][0], 2/3)

    def test_shared_fallback_in_full_panel(self):
        old = [dict(name=s, state=state, q4=dict(L=-1)) for s, state in
               [("a", 3), ("b", 3), ("a", 3), ("c", -1)]]
        votes = {k: 1 for k in ARMS}
        votes["C"] = -1
        table = {i: dict(votes=votes, margins=votes) for i in [0, 1]}
        table[2] = dict(votes={"B": 1}, margins={"B": 1})
        report, delta = metrics("q4", list(range(4)), old, [-1, 1, 1, -1],
                                [True, False, False, True], table)
        self.assertEqual(report["counts"]["B"]["side"], 3)
        self.assertEqual(report["counts"]["C"], dict(side=3, joint=2, gain=1, harm=1))
        np.testing.assert_equal(delta, [1, -1, 0, 0])
        self.assertEqual(report["tests"]["CB"]["margin"]["n"], 2)


if __name__ == "__main__":
    unittest.main()
