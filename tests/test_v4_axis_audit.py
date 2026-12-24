"""Check the label-free geometry audit against synthetic and frozen inputs.

Use unittest discovery for test_v4_axis_audit.py. No model or image access.
"""
import math
from pathlib import Path
import sys
import unittest
from xml.etree import ElementTree

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v4_axis_audit import (analyze, compare, differences, figure, first_pair, geometry,
                           load_rows, tally)
from mirrorframe.verification_v4 import hypotheses


def obj(x, z, heading=0., spread=.1):
    return dict(p=[x, 0, z], sigma_p=[.1, 0, .5], box=[x, z, x+1, z+1],
                fusion=dict(mu_fuse=heading, sigma_theta=spread),
                oa={"p_oa": [1.] + [0.] * 359})


class TestAxis(unittest.TestCase):
    def test_geometry_reach(self):
        a, b = obj(0, 0), obj(2, .4)
        front, lr = first_pair(a, b, True), first_pair(a, b, False)
        self.assertTrue(front["depth"])
        self.assertFalse(front["angular"])
        self.assertFalse(lr["depth"])
        self.assertAlmostEqual(front["axis_gap"], .4)
        self.assertAlmostEqual(front["turn_deg"] + lr["turn_deg"], 90.)
        self.assertTrue(first_pair(obj(0, 0, spread=.2), b, True)["angular"])
        self.assertTrue(first_pair(a, obj(3, 0), True)["near"])

    def test_coincident_has_no_bearing(self):
        row = first_pair(obj(1, 4), obj(1, 4), False)
        self.assertTrue(row["coincident"])
        self.assertIsNone(row["turn_deg"])
        self.assertFalse(row["angular"])

    def test_opposed_signs_and_tied_prior(self):
        a = obj(0, 0)
        pairs = [[0, 1, 1, 1.], [0, 2, 0, .9]]
        objects = {"0": a, "1": obj(2, .01), "2": obj(2, -3)}
        for neutral in (False, True):
            if neutral:
                a["oa"]["p_oa"][180] = 1.
            post = hypotheses(pairs, objects, "REL_VIS")
            y, p, _ = post.decide()
            q = dict(pairs=pairs, objects=objects, relation="REL_VIS",
                     raw=math.erf(.01 / math.sqrt(2 * (.5 + .04))))
            d = {"rules": {"none": dict(y=y, p=p, actions=[])}}
            r = geometry(q, d)
            self.assertTrue(r["target_only"])
            self.assertEqual(r["change"], not neutral)
            self.assertEqual(y, int(neutral))
            d["rules"]["none"]["p"] = .1
            with self.assertRaises(ValueError):
                geometry(q, d)

    def test_empty_and_invalid(self):
        self.assertEqual(geometry({"pairs": []}, {
            "rules": {"none": dict(y=-1, p=None, actions=[])}}), {})
        self.assertEqual(compare(-1, -1), "missing")
        with self.assertRaises(ValueError):
            compare(2, 0)
        self.assertEqual(tally([dict(none=1, sympl=-1)])["missing"], 1)

    def test_cluster_resampling(self):
        y = np.array([1, 0, 1, 0], bool)
        flags = {"pair": y, "empty": np.zeros(4, bool)}
        result = differences(y, flags, ["a", "a", "b", "b"])
        self.assertEqual(result["pair"]["ci95_pp"], [100., 100.])
        self.assertIsNone(result["empty"]["gap_pp"])
        self.assertEqual(result["empty"]["valid_draws"], 0)

    def test_snapshot(self):
        rows, _ = load_rows()
        self.assertEqual(len({r["id"] for r in rows}), 687)
        result = analyze(rows)
        self.assertEqual(result["REL_VIS"]["s2_missing"], 4)
        self.assertEqual(result["REL_VIS"]["flips"], 37)
        self.assertEqual(result["REL_LR"]["flips"], 26)
        self.assertEqual(result["REL_VIS"]["strata"]["angular"]["yes"]["n"], 98)
        self.assertEqual(result["REL_LR"]["strata"]["depth"]["yes"]["n"], 18)
        for r in rows:
            if r.get("change"):
                self.assertTrue(r["conflict"])
        ElementTree.fromstring(figure(result))
