"""Synthetic protocol checks for the training-only MQ23 hand transfer.

Run with python -B -m unittest discover -s tests -p 'test_mq23*.py' -v.
All rows here are invented small fixtures, with no dataset artifacts.
"""
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq23_join import hand, iou, interactions, match, training, valid
from mq23_arms import describe, geometry, fit, predict, crossfit, fold
from mq23_hands import locate, measure, support
from mq23_score import paired, passes
from mq23_transfer import combine, arm_features


def skeleton():
    return [[0, 0, 0]]*5 + [[80, 10, 2], [20, 10, 2], [90, 20, 2], [10, 20, 2],
                             [80, 30, 2], [20, 30, 2], [65, 70, 2], [35, 70, 2]]


def example(obj, part=6):
    return dict(hoi_id=49, human_bbox=[5, 5, 95, 95], object_bbox=obj,
                width=100, height=100, action_labels=[dict(human_part=part, partstate=0)])


def pose(i=0):
    return dict(box=[5, 5, 95, 95], size=(100, 100), photo=str(i), person=i, left=1,
                points=[[20, 30], [80, 30]])


def join_rows(labels, offset=0):
    return list(interactions(labels, {49: ("bottle", "hold"), 50: ("bottle", "touch")},
                             [pose()], Counter(), offset))


class Join(unittest.TestCase):
    def test_split(self):
        self.assertTrue(training("HICO_train2015_00000123.jpg"))
        with self.assertRaises(ValueError):
            training("HICO_test2015_00000123.jpg")

    def test_local_hands(self):
        self.assertEqual([hand([(k, 0)]) for k in (6, 9)], [1, 0])
        self.assertEqual(hand([(0, 0), (6, 3)]), "no_hold_state")
        self.assertEqual(hand([(6, 0), (9, 0)]), "bilateral")
        self.assertEqual(hand([(6, 0), (6, 23)]), "bilateral")

    def test_iou(self):
        self.assertEqual(iou([0, 0, 10, 10], [0, 0, 10, 5]), .5)
        self.assertFalse(valid([0, 0, 105, 100], 100, 100))
        self.assertFalse(valid([4, 2, 4, 8], 100, 100))

    def test_owner(self):
        p = pose()
        self.assertIs(match(p["box"], p["size"], [p]), p)
        self.assertEqual(match(p["box"], (101, 100), [p]), "no_pose")
        self.assertEqual(match([5, 5, 10, 10], p["size"], [p]), "low_iou")
        self.assertEqual(match(p["box"], p["size"], [p, pose(1)]), "ambiguous")

    def test_overlaps_and_duplicates(self):
        a = example([11, 22, 33, 44])
        self.assertEqual(len(join_rows([a, a])), 1)
        self.assertFalse(join_rows([a, example(a["object_bbox"], 9)]))
        self.assertFalse(join_rows([a, example([61, 72, 83, 94])]))
        self.assertFalse(join_rows([dict(a, hoi_id=50)]))
        self.assertEqual(join_rows([a], 1)[0]["obj"], (10, 21, 33, 44))

    def test_four_different_photos(self):
        items = [dict(pose=dict(pose(i), left=(i//2) ^ (i % 2)), name="bat", side=i//2)
                 for i in range(4)]
        self.assertEqual(support(items, [])["four_photos"], 1)
        items[-1]["pose"]["photo"] = "0"
        self.assertEqual(support(items, [])["four_photos"], 0)

    def test_dual_disjoint(self):
        a = dict(pose=pose(), name="apple", side=1, obj=[0, 0, 40, 60])
        b = dict(a, name="bottle", side=0)
        self.assertEqual(support([a, b], [])["dual_people"], 0)
        self.assertEqual(support([a, dict(b, obj=[41, 0, 60, 60])], [])["dual_people"], 1)

    def test_ties_and_cancellation(self):
        p = dict(pose(), pred={"wrong": 0})
        box = [10, 10, 85, 40]
        self.assertEqual(locate(p["points"], box), {"rectangle": None, "center": 0})
        res = measure([dict(pose=p, obj=box, side=0)])
        self.assertEqual(res["center"]["methods"]["wrong"]["cancelled"], 1)
        self.assertEqual(res["rectangle"]["methods"]["wrong"]["answer"], 0)


class Readout(unittest.TestCase):
    def test_body_rotation_and_exchange(self):
        arms = np.array(skeleton()[5:11])[:, :2].reshape(3, 2, 2).transpose(1, 0, 2)
        hip = np.array([50, 70])
        rot = np.array([[0, -1], [1, 0]])
        a = describe(arms, hip)
        b = describe(arms@rot*2+3, hip@rot*2+3)
        np.testing.assert_allclose(a["body"], b["body"])
        self.assertFalse(np.allclose(a["xy"], b["xy"]))
        for k, v in describe(arms[::-1], hip).items():
            np.testing.assert_allclose(v, -a[k])

    def test_anonymity(self):
        p = skeleton()
        a, la, x = geometry(p, 100, 100)
        for j in range(5, 13, 2):
            p[j], p[j+1] = p[j+1], p[j]
        b, lb, y = geometry(p, 100, 100)
        self.assertEqual(a, b)
        self.assertEqual(la, 1-lb)
        for key in x:
            np.testing.assert_equal(x[key], y[key])

    def test_bad_core_vs_bad_wrists(self):
        p = skeleton()
        p[5][2] = -1
        self.assertEqual(geometry(p, 100, 100)[1:], (1, None))
        p[9][0] = 100
        self.assertIsNone(geometry(p, 100, 100)[0])

    def test_weak_score(self):
        p = skeleton()
        for q in p[5:]:
            q[2] = .5
        self.assertIsNone(geometry(p, 100, 100)[0])
        p[9][2] = .49
        self.assertIsNone(geometry(p, 100, 100, [[80, 30], [20, 30]])[2])

    def test_mq8_proxy_order(self):
        k = skeleton()+[[0, 0, 0]]*120
        k[91:96] = [[10, 30, .9]]*5
        k[112:117] = [[90, 30, .9]]*5
        row = dict(id=1, joints=k, size=[100, 100], left_index=0, evidence_verified=False)
        f = arm_features(row, dict(id=1, points=[[10, 30], [90, 30]]))
        self.assertLess(f["xy"][0], 0)
        self.assertGreater(geometry(k, 100, 100)[2]["xy"][0], 0)

    def test_fit_and_fallback(self):
        feat = geometry(skeleton(), 100, 100)[2]
        rows = [dict(feat=feat, left=1)]*3+[dict(feat=feat, left=0)]
        b = fit(rows)
        self.assertTrue(np.allclose(b["body_bal"], 0))
        self.assertGreater(np.linalg.norm(b["body"]), .01)
        self.assertEqual(predict(None, b)["body_bal"], 1)
        with self.assertRaises(ValueError):
            fit(rows[:-1])

    def test_grouping(self):
        feat = geometry(skeleton(), 100, 100)[2]
        rows = [dict(photo=str(i), fold=fold(str(i)), left=j, feat=feat)
                for i in range(40) for j in (0, 1)]
        good, splits, _ = crossfit(rows)
        self.assertEqual(sum(d["held_out"] for d in splits), len(good))
        rows[0]["fold"] = (rows[0]["fold"]+1) % 4
        with self.assertRaises(ValueError):
            crossfit(rows)

    def test_compose(self):
        self.assertEqual(combine(1, False, 0, {"x": -1})["x"], 1)
        self.assertEqual(combine(0, True, 1, {"x": 1})["x"], 0)
        self.assertEqual(combine(0, True, 1, {"x": 0})["x"], 1)

    def test_gate(self):
        a = np.array([1, 1, 1], bool)
        b = paired(a, ~a, np.array([[0, 1, 2]]))
        held = dict(n=1, hits={"body_bal": 1, "other": 1})
        self.assertTrue(passes({"other": b}, held))
        self.assertFalse(passes({"other": dict(b, ci=[0, 100])}, held))
        self.assertFalse(passes({"other": dict(b, pp=2.9)}, held))
        held["hits"]["body_bal"] = 0
        self.assertFalse(passes({"other": b}, held))


if __name__ == "__main__":
    unittest.main()
