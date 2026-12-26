"""Synthetic tests for the MQ27 training source audit and fixed-resolution policies.

Usage: python -B -m unittest discover -s tests -p 'test_mq27*.py' -v.
No real participants, images or benchmark answers.
"""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from mq16_score import Cluster
from mq27_compare import check, interaction, evaluate
from mq27_inventory import inventory
from mq27_views import low_mask, margins, predict
from mq27_kit import members, decode, joint, select, prior, support, summarize


class Events(unittest.TestCase):
    def test_source_exposure(self):
        questions = [dict(id=i, question="Which hand moves?", options=["A", "B"]) for i in range(3)]
        src = [dict(id=i, source_group=i, image_sha256=str(i)) for i in range(3)]
        inputs = [dict(id=i, sha=str(i)) for i in range(3)]
        result = inventory(inputs[:1], inputs[1:2], [True], questions, src)
        self.assertEqual(result["source_group"]["unseen"], 1)
        self.assertEqual(result["question"]["prior_and_mq8"], 1)
        inputs[0]["sha"] = "mismatch"
        with self.assertRaises(ValueError):
            inventory(inputs[:1], inputs[1:2], [True], questions, src)

    def test_whitelist(self):
        template = "bimacs_rgbd_data_ground_truth/subject_{}/task_6_w_hard_drive/take_2.json"
        names = [template.format(i) for i in (1, 6)]
        self.assertEqual(members(names), {(1, 6, 2): names[0]})

    def test_path_and_duplicates(self):
        p = "bimacs_rgbd_data_ground_truth/subject_1/task_6_w_hard_drive/take_2.json"
        for names in (["../"+p], [p, p], [p+".tmp"]):
            with self.assertRaises(ValueError):
                members(names)

    def test_decode(self):
        self.assertEqual(decode([0, 5, 2, None, 4]), [5, 5, None, None])

    def test_corrupt_intervals(self):
        for arr in ([1, 3, 9], [0, 3, 5, 2, 4], [0, 2], [0, 14, 3], [0, True, 4]):
            with self.assertRaises(ValueError):
                decode(arr)

    def test_mismatched_frames(self):
        with self.assertRaises(ValueError):
            joint(dict(left_hand=[0, 2, 15], right_hand=[0, 3, 16]))

    def test_align_half_open_and_merge(self):
        runs = joint(dict(left_hand=[0, 5, 8, 5, 18], right_hand=[0, 6, 15, 7, 18]))
        self.assertEqual(runs, [(0, 15, 5, 6), (15, 18, 5, 7)])
        self.assertEqual(select(runs), [(15, 0, 5, 6, 1)])

    def test_switch_and_earliest(self):
        runs = [(0, 20, 7, 5), (20, 40, 5, 7), (40, 70, 5, None)]
        out = summarize({(1, 5, 4): runs})
        self.assertEqual((out["fixed_left"], out["switches"], out["records"]), (1, 1, 1))

    def test_broader_only(self):
        runs = [(0, 20, 3, 5), (20, 60, 4, 4), (60, 80, 2, 6)]
        self.assertEqual(select(runs), [])
        self.assertEqual(select(runs, broad=True), [(20, 0, 3, 5, 1)])

    def test_pair_counts(self):
        items = [(1, 2, 5, 7, 1)]*4+[(1, 2, 5, 7, 0), (2, 2, 5, 7, 0)]
        self.assertEqual(support(items, (0, 1, 2, 3))["pairs"], 1)
        self.assertEqual(support(items, (1, 2, 3))["pairs"], 2)
        self.assertEqual(support(items, (1, 2, 3))["two_people_each"], 0)

    def test_person_leakage(self):
        items = [(1, 2, 5, 7, 1)]*9+[(2, 2, 5, 7, 0)]
        self.assertEqual(prior(items, (2, 3))["hits"], 0.)
        self.assertEqual(prior(items[:9], (2, 3))["hits"], 4.5)


class Routing(unittest.TestCase):
    def test_order(self):
        job = dict(id="item", image_id="item")
        r = margins([job], [dict(job, view="choice1", scores=[3., 1.]),
                            dict(job, view="choice0", scores=[2., 1.])])
        np.testing.assert_array_equal(r, [[-1, 2]])

    def test_wrong_image(self):
        r = dict(id="q", image_id="mismatch", view="choice1", scores=[1, 3])
        with self.assertRaises(ValueError):
            margins([r], [r])

    def test_decision_sign_and_fallback(self):
        p = predict(np.array([[1., -2.], [-3., 5.], [0., 0.]]), np.ones((3, 2)), np.array([1, -1, 0]))
        for key, value in dict(A=[-1, 1, 0], R=[1, 1, 0], B=[1, -1, 0], O=[-1, -1, 0],
                               F=[-1, -1, 0]).items():
            np.testing.assert_array_equal(p[key], value)

    def test_low_eligibility_and_tie(self):
        match = low_mask(np.array([0, 1, 1, 2]), np.array([0, -1, -1, 1]))
        np.testing.assert_array_equal(match, [False, True, False, False])

    def test_resample_missing_group(self):
        boot = Cluster(["a", "b"])
        gap = interaction(boot, np.array([1, -1]), np.array([1, -1]))
        self.assertTrue(0 < gap["valid"] < len(boot.w))
        self.assertEqual(gap["ci_pp"], [200., 200.])
        self.assertIsNone(interaction(boot, np.array([1, -1]), np.array([1, 1]))["ci_pp"])

    def test_ties_are_retained(self):
        p = predict(np.array([[1., -1.], [1., 1.]]), np.ones((2, 2)), np.array([0, 1]))
        p["low_g"] = np.array([False, True])
        out = evaluate(p, np.array([True, True]), "g", np.array(["a", "b"]), np.ones(2))
        self.assertEqual(out["correct"]["A"], 1)
        self.assertEqual(out["sensitivity"]["R"], dict(first=2, half=1.5, ties=1))

    def test_both_baselines_required(self):
        pos = {"ci_pp": [.1, 1.]}
        out = dict(pairs=dict(R_A=pos, R_B=pos), interaction=pos)
        self.assertTrue(check(out))
        out["pairs"]["R_B"] = {"ci_pp": [0., 1.]}
        self.assertFalse(check(out))


if __name__ == "__main__":
    unittest.main()
