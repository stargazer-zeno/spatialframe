"""Synthetic MQ60 tests. Run unittest discover -s tests -p 'test_mq60*.py'."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq60_panel import select
from mq60_pose import route, fingerprint
from mq60_capture import inputs
from mq60_score import row, summary, gate, policies


class Transfer(unittest.TestCase):
    def setUp(self):
        self.r = dict(name="kite", sha="x", person=[1, 1, 99, 99], size=[100, 100])
        self.jobs = []
        self.w = [[70, 20, .5], [20, 30, .1]]
        self.gold = dict(sha="x", side=1, wrist="both", points=[[20, 30], [70, 20]])
        self.z = np.zeros((2, 2, 10))
        self.z[0, 0, 0] = self.z[0, 1, 1] = 1
        self.z[1, 0, 6] = self.z[1, 1, 8] = 2

    def build(self):
        return route(self.r, 0, self.w, self.jobs)

    def test_selection(self):
        z = [dict(name="cat", sha=str(i), photo=str(i), person=i, side=i % 2) for i in range(40)]
        z.append(dict(z[0], name="vase"))
        a = select(z)
        b = select([dict(r, side=1-r["side"]) for r in reversed(z)])
        self.assertEqual([r["sha"] for r in a], [r["sha"] for r in b])
        self.assertEqual((a[0]["name"], len(a), len({r["sha"] for r in a})), ("vase", 17, 17))

    def test_binding(self):
        a = dict(self.r, image="old/p.jpg")
        self.assertEqual(fingerprint([a]), fingerprint([dict(a, image="new/p.jpg")]))
        self.assertNotEqual(fingerprint([a]), fingerprint([dict(a, name="tie")]))

    def test_weak(self):
        m = self.build()
        self.assertEqual(m, dict(count=1, action=[1, 1], best=0, direct=0))
        self.assertEqual(self.jobs[1]["points"], [[20, 30], [70, 20]])
        self.assertEqual(policies(m, 0, 0), dict(D=0, A=0, W=1, B=0, R=0))

    def test_bounds(self):
        self.w[1] = [100, 20, .9]
        m = self.build()
        self.assertEqual(m["count"], 1)
        self.assertEqual(policies(m, 1, None), dict(D=1, A=0, W=1, B=0, R=1))

    def test_tied_best(self):
        self.w[1] = [70, 50, .5]
        m = self.build()
        self.assertEqual((m["count"], m["best"], m["action"]), (2, None, None))
        self.assertEqual(set(policies(m, -1, None).values()), {-1})

    def test_two_reliable(self):
        self.w[1][2] = .7
        self.assertEqual(policies(self.build(), 1, 1), dict(D=1, W=0, A=0, R=0, B=1))

    def test_neither(self):
        self.w[0][2] = .4999
        self.assertEqual(set(policies(self.build(), 0, None).values()), {0})
        self.assertEqual(len(self.jobs), 1)

    def test_diagnostic(self):
        r = row(self.r, self.build(), self.gold, self.z, self.jobs)
        self.assertEqual(r["check"], dict(unique=True, located=True, identity=False,
                                           action=False, cancelled=True))
        self.assertEqual(r["pred"], dict(W=1, A=0, R=0, D=0, B=0))

    def test_missing(self):
        g = dict(self.gold, wrist="left", points=[[10, 20], None])
        r = row(self.r, self.build(), g, self.z*0, self.jobs)
        self.assertIsNone(r["check"])
        self.assertEqual(r["pred"]["W"], -1)
        stats = summary([r])
        self.assertEqual(stats["annotation"]["none"]["n"], 0)
        self.assertEqual(stats["all"]["missing"]["D"], 1)

    def test_gate(self):
        s = summary([row(self.r, self.build(), self.gold, self.z, self.jobs)])
        self.assertTrue(gate(dict(q4=s, q8=s)))
        s["gaps"]["W-A"]["all"]["ci"][0] = 0.
        self.assertFalse(gate(dict(q4=s, q8=s)))

    def test_blind_direct(self):
        from PIL import Image
        self.build()
        with patch("mq60_capture.photo", return_value=Image.new("RGB", (100, 100))):
            items, stamps = inputs(self.jobs[0])
        self.assertEqual(stamps[0][0], stamps[1][0])
        self.assertIn("A. Left", items[0][1])
        self.assertIn("A. Right", items[1][1])
        self.assertNotIn("ring", items[0][1])
