"""Synthetic MQ59 comparisons. Run unittest discover -s tests -p 'test_mq59*.py'."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq59_capture import inputs
from mq59_data import proposals
from mq59_score import unary, paired, gate, assemble


class Proposals(unittest.TestCase):
    def setUp(self):
        self.a = [[10, 20, .2], [45, 70, .5]]
        self.b = [[50, 70, .7], [78, 20, .2]]
        self.size = [100, 100]

    def test_reverse(self):
        k, opts = proposals(self.a, self.b, self.size)
        self.assertEqual(k, 1)
        self.assertEqual(opts["W"]["points"], [[10, 20], [45, 70]])
        self.assertEqual(opts["M"]["points"], [[21, 20], [45, 70]])

    def test_bounds(self):
        self.b[1][0] = 100
        _, opts = proposals(self.a, self.b, self.size)
        self.assertIsNone(opts["M"])
        self.assertIsNotNone(opts["W"])

    def test_cross(self):
        self.b[1][0] = 12
        _, opts = proposals(self.a, self.b, self.size)
        self.assertEqual(opts["M"]["left"], 1)
        self.assertEqual(opts["W"]["left"], 0)

    def test_only_one(self):
        self.a[0][2] = .5
        self.assertIsNone(proposals(self.a, self.b, self.size))
        self.a[0][2] = self.a[1][2] = .49
        self.assertIsNone(proposals(self.a, self.b, self.size))

    def test_no_marker(self):
        from PIL import Image
        row = dict(person=[1, 1, 88, 86], name="bottle")
        with patch("mq59_capture.photo", side_effect=lambda _: Image.new("RGB", (90, 90))):
            a, stamps = inputs(dict(row, kind="one", points=[[20, 20]]))
            b, ctrl = inputs(dict(row, kind="none", points=[]))
            self.assertEqual([j[1] for j in a], [j[1] for j in b])
            self.assertNotEqual(stamps[0][0], ctrl[0][0])
            self.assertEqual(stamps[0][0], stamps[1][0])
            self.assertNotEqual(stamps[0][1], stamps[1][1])
            with self.assertRaises(ValueError):
                inputs(dict(row, kind="none", points=[[10, 10]]))


class Scores(unittest.TestCase):
    def test_option_order(self):
        z = np.zeros((2, 10))
        z[:, 0] = 3
        self.assertEqual(unary(z), -1)
        z[0, 0] += 1
        self.assertEqual(unary(z), 0)
        self.assertEqual(unary(z[::-1]), 1)
        z[1, 0] = np.nan
        with self.assertRaises(ValueError):
            unary(z)

    def test_unary_is_not_screen_side(self):
        jobs = [dict(kind="one", i=0, sha="h"), dict(kind="none", i=0, sha="h")]
        y = dict(i=0, noun="pen", side=0, direct=0)
        info = dict(anchor=1, refs=dict(S=[0, None], Z=[1, None], W=None, M=None))
        p = dict(noun="pen", truth=0, R=dict(available=False), U=dict(available=True), C={})
        z = np.zeros((2, 2, 10))
        z[0, 0, 0] = z[1, 0, 1] = 5.
        r, = assemble(jobs, [info], [dict(name="pen", sha="h")], [y], [p], z)
        self.assertEqual([r[k]["answer"] for k in ("A", "O", "S", "Z", "M", "W")], [1, 0, 1, 0, 0, 0])

    def test_noun_resampling(self):
        a = np.array([1, 0, 1, 1])
        b = np.array([0, 1, 0, 0])
        v = paired(a, b, np.array([True, True, False, False]), np.array(["a", "a", "b", "c"]))
        self.assertEqual((v["groups"], v["n"], v["ci"]), (1, 2, [0., 0.]))

    def test_control_drift(self):
        r = dict(noun="pen", truth=1, U=dict(answer=0), C=dict(answer=1), R=dict(answer=1))
        with self.assertRaises(ValueError):
            assemble([], [None], [dict(name="pen")], [dict(i=0, noun="pen", side=1)], [r], [])

    def test_decision(self):
        def model():
            return dict(gaps={k: dict(all=dict(ci=[.5, 1.], pp=.8)) for k in
                              ("U-W", "U-M", "S-R", "S-A", "S-Z", "S-W", "W-A", "W-R")})
        x, y = model(), model()
        self.assertTrue(all(gate(dict(q4=x, q8=y)).values()))
        y["gaps"]["S-W"]["all"]["pp"] = 0
        x["gaps"]["W-A"]["all"]["ci"][0] = 0
        y["gaps"]["U-M"]["all"]["ci"][0] = -1
        self.assertFalse(any(gate(dict(q4=x, q8=y)).values()))
