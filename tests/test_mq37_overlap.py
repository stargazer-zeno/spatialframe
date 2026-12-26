"""Synthetic MQ37 tests. Run unittest discover -s tests -p 'test_mq37*.py'."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq37_run import run
from mq37_source import state_of
from mq37_pool import analysis, overlap, policy, strata, MAIN, DIRECT


class Visibility(unittest.TestCase):
    def setUp(self):
        self.pose = np.zeros((133, 3))
        self.size = (200, 200)

    def count(self):
        return state_of(self.pose, self.size)

    def test_missing_or_single(self):
        self.assertEqual(self.count(), 0)
        self.pose[9] = [20, 80, .5]
        self.assertEqual(self.count(), -1)
        self.pose[9, 2] = .49999
        self.pose[10] = [90, 80, .8]
        self.assertEqual(self.count(), 1)

    def test_dense_overrides_wrist(self):
        self.pose[91:95, :] = [19, 25, .8]
        self.assertEqual(self.count(), 0)
        self.pose[95] = [19, 25, .9]
        self.assertEqual(self.count(), -1)
        self.pose[10] = [40, 30, .9]
        self.assertEqual(self.count(), 3)

    def test_minimum_and_tie(self):
        self.pose[9] = [10, 20, .51]
        self.pose[10] = [17, 20, .51]
        self.assertEqual(self.count(), 2)
        self.pose[10, 0] = 18
        self.assertEqual(self.count(), 3)
        self.pose[10] = [10, 90, .6]
        self.assertEqual(self.count(), 2)

    def test_invalid(self):
        self.pose[11, 2] = np.nan
        with self.assertRaises(ValueError):
            self.count()

    def test_missing_pair_cannot_be_marked(self):
        with self.assertRaises(ValueError):
            strata(np.array([1]), np.array([0]))


class Pools(unittest.TestCase):
    def setUp(self):
        self.y = np.ones(8, int)
        self.g = np.arange(8)
        self.d = {k: -np.ones((8, 4), int) for k in MAIN}
        self.d.update({k: -np.ones(8, int) for k in DIRECT})
        self.d.update(h=np.array([1, -1, -1, 1, 0, 0, 0, 0]),
                      state=np.array([3, 3, 3, 3, 0, -1, 1, 2]))
        self.d["H"][0] = 1
        self.d["BBh"][1] = 1
        self.d["H"][2] = self.d["BBh"][2] = 1
        self.d["color"][3, :2] = 1
        self.d["word"][5] = 1
        self.d["single"] = policy(self.d["M"], self.d["state"])

    def inspect(self):
        return analysis(self.d, self.y, self.g)

    def test_partition(self):
        r, f = self.inspect()
        a = r["stats"]["all"]
        self.assertEqual(a["partition"], dict(H=4, BBh=4, both=4, neither=20))
        self.assertEqual(a["color_only"], 2)
        self.assertEqual(a["missing_cells"], 18)
        self.assertEqual(a["joint"], 4)
        self.assertEqual(a["expanded_joint"], 3)
        self.assertEqual(f["joint"].tolist(), [False]*4+[True]*4)
        self.assertFalse(r["validate_single"])

    def test_one_is_anatomical(self):
        r, _ = self.inspect()
        s = r["stats"]["one"]
        self.assertEqual(s["single"]["saved"], 4)
        self.assertEqual(s["difference"]["mean"]["gains"], 1)
        self.assertEqual(s["difference"]["all"]["gains"], 1)
        self.assertEqual(r["stats"]["missing"]["single"]["hits"], 0)

    def test_no_gold_used_by_policy(self):
        z = policy(self.d["M"], self.d["state"])
        self.y *= -1
        np.testing.assert_array_equal(z, self.d["single"])
        self.assertEqual(self.inspect()[0]["stats"]["one"]["single"]["lost"], 4)

    def test_overlap(self):
        _, f = self.inspect()
        for k in MAIN:
            self.d[k][5] = 1
        self.d["single"] = policy(self.d["M"], self.d["state"])
        _, b = self.inspect()
        s = strata(self.d["h"], self.d["state"])
        x = overlap(s, dict(q4=f, q8=b))["all"]
        self.assertEqual((x["intersection"], x["union"], x["q4_only"]), (3, 4, 1))

    def test_invalid_artificial_fallback(self):
        self.d["color"][5, 2] = 1
        with self.assertRaises(ValueError):
            self.inspect()

    def test_abstentions_not_joint_wrong(self):
        self.d["M"][1, 1] = 0
        with self.assertRaises(ValueError):
            self.inspect()

    def test_groups_empty(self):
        self.d["state"][5:7] = 0
        self.d["single"] = policy(self.d["M"], self.d["state"])
        r, _ = self.inspect()
        self.assertNotIn("difference", r["stats"]["one"])
        self.assertFalse(r["validate_single"])

    @patch("mq37_run.answers")
    @patch("mq37_run.evidence")
    @patch("mq37_run.check", side_effect=ValueError("seal drift"))
    def test_drift_prevents_scoring(self, check, evidence, answers):
        with self.assertRaises(ValueError):
            run(*([None]*8))
        answers.assert_not_called()
        evidence.assert_not_called()
