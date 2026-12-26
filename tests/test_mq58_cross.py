"""Synthetic MQ58 controls. Run unittest discover -s tests -p 'test_mq58*.py'."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq58_pose import reflect, pair, consistent, branches, build
from mq58_score import match, predict, decode, table, gate


class Views(unittest.TestCase):
    def setUp(self):
        self.a = [[80, 12, .8], [20, 10, .3]]
        self.b = [[78, 10, .75], [18, 14, .4]]
        self.size = (100, 80)

    def test_reflect(self):
        v = reflect(self.a, 100)
        self.assertEqual(v, [[79, 10, .3], [19, 12, .8]])
        self.assertEqual(reflect(v, 100), self.a)

    def test_single(self):
        d, s = branches(self.a, self.b, self.size)
        self.assertEqual(s, "recovered")
        self.assertIsNone(d["R"])
        self.assertIsNone(d["F"])
        self.assertEqual(d["C"], d["U"])
        self.assertEqual(d["C"], dict(points=[[19., 12.], [80, 12]], left=1))

    def test_identity_reversal(self):
        d, s = branches(self.a, [self.b[1][:2]+[.8], self.b[0]], self.size)
        self.assertEqual(s, "geometry")
        self.assertIsNone(d["C"])
        self.assertIsNotNone(d["U"])

    def test_distance_boundary(self):
        self.assertFalse(consistent([[0, 0], [20, 0]], [[0, 10], [20, 10]]))
        self.assertTrue(consistent([[0, 0], [20, 0]], [[0, 9], [20, 9]]))

    def test_anchor(self):
        self.b[0][2] = .499
        d, s = branches(self.a, self.b, self.size)
        self.assertEqual(s, "anchor")
        self.assertIsNone(d["C"])
        self.assertIsNotNone(d["U"])

    def test_invalid(self):
        self.a[1][0] = 100
        d, s = branches(self.a, self.b, self.size)
        self.assertEqual(s, "outside")
        self.assertIsNone(d["C"])
        self.assertIsNone(pair([[20, 3], [20, 55]]))
        self.a[1][2] = np.nan
        with self.assertRaises(ValueError):
            branches(self.a, self.b, self.size)

    def test_original(self):
        self.a[1][2] = .5
        d, s = branches(self.a, self.b, self.size)
        self.assertEqual(s, "original_pair")
        self.assertEqual(d["C"], d["R"])
        self.assertIsNone(d["F"])

    def test_archive_dedup(self):
        self.a[1][2] = .6
        jobs, private, c = build([{"size": self.size}]*2, [self.a]*2, [reflect(self.a, 100)]*2)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(len(set(c["coverage"].values())), 1)
        for i, (r, m) in enumerate(zip(jobs, private)):
            self.assertEqual(set(r), {"size", "i", "points"})
            self.assertEqual(m["refs"]["R"], [i, 1])
            self.assertEqual(m["refs"]["R"], m["refs"]["C"])


class Metrics(unittest.TestCase):
    def test_colors(self):
        z = np.zeros((2, 10))
        z[:, 8] = 15
        self.assertEqual(predict(z), -1)
        z[1, 6] = 2
        self.assertEqual(predict(z), 1)
        self.assertEqual(predict(z[::-1]), 0)

    def test_assignment(self):
        truth = [[0, 0], [2, 10]]
        self.assertEqual(match([[0, 10], [2, 0]], truth), (1, True))
        self.assertEqual(match([[0, 20], [2, 20]], [[0, 0], [2, 0]]), (0, False))
        self.assertEqual(match([[1, 0], [1, 2]], [[0, 0], [2, 0]]), (-1, False))

    def test_parity(self):
        jobs = [dict(points=[[0, 10], [2, 0]], i=0, sha="x")]
        truth = dict(points=[[0, 0], [2, 10]], sha="x")
        rec = dict(i=0, target=0, left=1, direct=0)
        d = decode([0, 1], jobs, [0], truth, rec)
        self.assertFalse(d["identity_ok"] or d["action_ok"])
        r = table([dict(C=d, truth=1)], "C", [True])
        self.assertEqual((r["both_wrong"], r["correct"]), (1, 1))
        self.assertEqual(decode(None, jobs, [0], truth, rec)["answer"], 0)

    def test_gate(self):
        def fake(pp):
            return dict(overall={"C": dict(used=100, n=112)},
                        subsets={"recovered": {"C": dict(located_identity=9, n=16)}},
                        gaps={k: dict(ci=[.1, 4], pp=pp) for k in ("C-R", "C-F", "C-D", "R-D", "C-U")})
        self.assertTrue(gate(dict(q4=fake(1), q8=fake(1)))["advance"])
        self.assertFalse(gate(dict(q4=fake(1), q8=fake(0)))["advance"])
        data = fake(1)
        data["gaps"]["C-R"]["ci"][0] = 0
        self.assertFalse(gate(dict(q4=data, q8=fake(1)))["advance"])
