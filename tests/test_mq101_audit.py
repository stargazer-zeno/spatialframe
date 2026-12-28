"""Synthetic checks for MQ101. Run python -B -m unittest discover -s tests -p 'test_mq101*.py' -v.

Inputs are small fixtures, with no dataset, historical decisions or network needed.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mq101_audit as m


class StepAudit(unittest.TestCase):
    def test_reorder_by_id(self):
        rows = [{"i": 5}, {"i": 2}]
        self.assertEqual(m.reorder(rows, [2, 5]), rows[::-1])
        for ids in ([5, 5], [5, 3], [5]):
            with self.assertRaises(ValueError):
                m.reorder(rows, ids)
        with self.assertRaises(ValueError):
            m.reorder(rows + rows, [5, 2, 5, 2])

    def test_double_flip_preserves_answer(self):
        e, h = np.array([1, -1]), np.array([-1, 1])
        arms = m.alternatives(e, -e, h, -h)
        np.testing.assert_array_equal(arms["I"], -e)
        np.testing.assert_array_equal(arms["J"], e)

    def test_missing_elbow_and_abstention(self):
        e, h = np.array([1, 0, -1]), np.array([-1, 1, 0])
        arms = m.alternatives(e, e, h, np.array([0, -1, 0]))
        np.testing.assert_array_equal(arms["J"], e)

    def test_mutating_fallback_rejected(self):
        a = np.ones(2, int)
        zero = a * 0
        with self.assertRaises(ValueError):
            m.alternatives(a, -a, zero, zero)
        with self.assertRaises(ValueError):
            m.alternatives(a, a, zero, a)

    def test_hindsight_counts_unique_repairs_and_keeps_fallback(self):
        e = np.array([-1, -1, 1, -1])
        l = np.array([1, -1, -1, -1])
        h = np.array([1, 1, -1, 0])
        elbow = np.array([-1, 1, 1, 0])
        v = dict(m.alternatives(e, l, h, elbow), h=h, elbow=elbow, state=3*abs(h), D=e, old=l)
        result = m.ceiling(v, np.ones(4, int))
        self.assertEqual(result["both_single_rescues"], 1)
        self.assertEqual(result["hindsight"], 2)
        self.assertEqual(result["joint_only"], 0)
        self.assertEqual(result["ideal_pair_answer"], 3)
        self.assertEqual(result["unchanged_fallback_errors"], 1)
        self.assertEqual(result["gap_pp"], 25.0)

    def test_joint_can_recover_an_abstention(self):
        e = np.array([0])
        h = np.array([1])
        v = dict(m.alternatives(e, -h, h, -h), h=h, elbow=-h, state=3*h, D=e, old=-h)
        self.assertEqual(m.ceiling(v, h)["joint_only"], 1)

    def test_disallow_missing_gold_and_invalid_predictions(self):
        x = np.ones(2, int)
        for a, y in ((x, 0*x), (x*2, x), (x[:1], x), (x*np.nan, x)):
            with self.assertRaises(ValueError):
                m.paired(x, a, y)

    def test_cluster_resampling_and_pairing(self):
        y = np.array([1, 1, -1])
        a = np.array([0, 1, -1])
        b = np.array([1, -1, 1])
        combined = m.paired(a, b, y, np.zeros(3, int))
        self.assertEqual([combined[k] for k in ("gain", "harm", "net")], [1, 2, -1])
        self.assertEqual(combined["ci95_pp"], [-33.333, -33.333])
        separate = m.paired(a, b, y, np.array([1, 2, 2]))
        self.assertEqual(separate["ci95_pp"], [-100.0, 100.0])

    def test_identity_is_independent_of_answer(self):
        record = dict(sha="x", noun="ball", shared=False, strict=True, wrists=[[8, 0], [0, 0]])
        joint = dict(sha="x", joints=[None]*9 + [[0, 0], [8, 0]], evidence_verified=False)
        item = m.wrist_row(record, joint, [[0, 0], [8, 0]])
        self.assertNotEqual(item["ref"], item["pose"])
        self.assertTrue(item["located"])
        self.assertEqual(item, m.wrist_row(dict(record, y=0), joint, [[0, 0], [8, 0]]))
        missing = m.wrist_row(dict(record, sha="z"), dict(joint, sha="z"), None)
        r = m.wrist_cell([item, missing])
        self.assertEqual(r["unmatched"], 1)
        self.assertEqual(r["strict_located"]["disagreements"], 1)

    def test_ties_cannot_certify_identity(self):
        record = dict(sha="x", noun="ball", shared=False, strict=True, wrists=[[0, 0], [2, 0]])
        joint = dict(sha="x", joints=[None]*9 + [[1, 0], [1, 1]], evidence_verified=False)
        item = m.wrist_row(record, joint, [[1, 0], [1, 1]])
        self.assertEqual(item["ref"], 0)
        self.assertFalse(item["located"])

    def test_duplicates_and_wrong_photos_rejected(self):
        with self.assertRaises(ValueError):
            m.wrist_cell([dict(sha="same")]*2)
        with self.assertRaises(ValueError):
            m.wrist_row(dict(sha="a"), dict(sha="b"), None)
