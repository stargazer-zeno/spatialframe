"""Exercise the integrated controller and paired inference on synthetic inputs.

Run python -B -m unittest discover -s tests -p 'test_mq138*.py' -v.
No image files, labels or inference services are needed.
"""
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq138_policy import dispatch
from mq138_lock import model_call
from mq138_score import exact, holm, main, paired, singles, lock
from mq138_audit import coefficient_tail

same = np.testing.assert_array_equal
STEP = "Which leg is stepping forward?"
UP = "Which leg is raised?"
COAT = "Which leg of the man in a coat is stepping forward?"


def pose(ys=()):
    p = [[0, 0, 0] for _ in range(133)]
    for i, v in enumerate(ys):
        if v is not None:
            p[13+i] = [20 if i%2 == 0 else 80, v, .7]
    return p


def scenario(q=STEP, frame=(), people=((30, 60, 40, 80),), arm="Full", maps=None):
    called = []
    def det(req):
        called.append("detect")
        return dict(person=[dict(box=[50*i, 0, 50*i+46-3*i, 90], score=.8-.1*i, label="person")
                            for i in range(len(people))])
    def crop(k, b):
        called.append(k)
        return pose(people[k-1])
    def depth():
        called.append("maps")
        return maps
    row = dispatch(q, "leg", (100, 100), pose(frame), depth, det, crop, arm)
    return row, called


class Controller(unittest.TestCase):
    def test_direct_requests_nothing(self):
        r = dispatch(STEP, "leg", (100, 100), None, None, None, None, "D")
        self.assertEqual((r["kind"], r["use"]["frame"]), ("direct", 0))

    def test_base_pair_orientation(self):
        for k in ("X", "L"):
            r, actions = scenario(frame=(30, 40, 50, 60), arm=k)
            self.assertEqual((r["order"], r["kind"], actions), (1, "original", []))

    def test_frame_height_without_both_knees(self):
        r, actions = scenario(UP, (30, None, 40, 80))
        self.assertEqual((r["kind"], r["vote"], actions), ("geometry", -1, []))
        r, _ = scenario(UP, (30, None, 40, 80), arm="no_geometry")
        self.assertEqual(r["kind"], "direct")

    def test_depth_only_when_needed(self):
        maps = np.tile(np.arange(100)[:, None], (2, 1, 100))
        r, calls = scenario(frame=(30, 40, 50, 60), maps=maps)
        self.assertEqual((r["kind"], r["vote"], calls), ("depth", 1, ["maps"]))
        r, calls = scenario(frame=(30, 40, 50, 60), arm="no_depth")
        self.assertEqual((r["kind"], calls), ("original", []))

    def test_inconsistent_maps_paid_once(self):
        maps = np.tile(np.arange(100)[:, None], (2, 1, 100))
        maps[1] *= -1
        r, _ = scenario(frame=(30, 40, 50, 60), maps=maps)
        self.assertEqual((r["kind"], r["use"]["depth"]), ("original", 2))

    def test_local_measurement_precedes_single(self):
        r, calls = scenario(UP, (None, 45, None, 90))
        self.assertEqual((r["kind"], r["vote"], calls), ("local", -1, ["detect", 1]))
        for arm in ("M", "no_G"):
            r, calls = scenario(UP, (None, 45, None, 90), arm=arm)
            self.assertEqual((r["kind"], r["vote"], calls), ("single", 1, []))

    def test_veto_and_restoration_share_one_pose(self):
        r, calls = scenario(UP, people=((30, 20, 60, 60),))
        self.assertEqual((r["kind"], calls), ("restored", ["detect", 1]))
        r, calls = scenario(UP, people=((30, 20, 60, 60),), arm="no_restored")
        self.assertEqual((r["kind"], calls), ("direct", ["detect", 1]))

    def test_no_projection_still_pays_detection_for_supplement(self):
        r, calls = scenario(frame=(20, None, 40, None), arm="no_E")
        self.assertEqual((r["kind"], calls), ("single", ["detect"]))
        r, calls = scenario(COAT, arm="no_E")
        self.assertEqual((r["kind"], calls), ("supplement", ["detect", 1]))

    def test_direction_high_and_low(self):
        for q, sign in ((STEP, 1), ("Which leg is stepping back?", -1)):
            r, calls = scenario(q)
            self.assertEqual((r["kind"], r["vote"], calls), ("projection", sign, ["detect", 1]))

    def test_original_refusal_and_consensus(self):
        boxes = ((20, 60, 40, 80), (60, 20, 80, 40))
        for arm, key, wanted in (("Full", "direct", []), ("Max", "supplement", [1]),
                                 ("Consensus", "direct", [1, 2])):
            r, calls = scenario(people=boxes, arm=arm)
            self.assertEqual((r["kind"], calls), (key, ["detect", *wanted]))

    def test_unresolved_question_no_new_rule(self):
        r, calls = scenario("Which leg is about to step forward?", frame=(20, None, 40, None))
        self.assertEqual((r["kind"], calls), ("single", []))


class Replays(unittest.TestCase):
    def test_tiles_and_tied_prompt(self):
        ref = dict(tiles=[4], D_vote=np.array([[1, -1, 0]]), D_cost=[2020])
        vote, fee = model_call("D", "direct", 0, ref)
        same(vote, [1, -1, 0])
        same(fee, [2020, 8, 4])

    def test_only_iv_changes_when_removing_explicit_side(self):
        ref = dict(tiles=[3], AV_vote=np.array([[1, 1, 1]]), AV_cost=[2000], VL_vote=[-1],
                   VL_cost=[1900], V=[3], part=["foot"])
        vote, fee = model_call("Anonymous", "restored", 0, ref)
        same(vote, [1, 1, -1])
        same(fee, [1900, 6, 6])
        same(ref["AV_vote"][0], [1, 1, 1])
        ref["part"] = ["hand"]
        with self.assertRaises(ValueError):
            model_call("Anonymous", "restored", 0, ref)

    def test_seal_before_training_answers(self):
        with patch("mq138_score.seal", side_effect=ValueError), patch("mq138_score.answers") as read:
            with self.assertRaises(ValueError):
                main(None, Path("."), "bad", None)
            read.assert_not_called()


class Inference(unittest.TestCase):
    def test_exact_group_swaps_and_cancellation(self):
        g = np.array([1, 1, 2, 2, 3, 4])
        change = np.array([1, -1, 1, 1, -1, 1])
        scores = [int(np.dot(signs, [0, 2, -1, 1])) for signs in itertools.product([-1, 1], repeat=4)]
        truth = sum(abs(v) >= 2 for v in scores)/len(scores)
        self.assertEqual(exact(change, g), truth)
        self.assertEqual(coefficient_tail(change, g), truth)
        self.assertEqual(exact(change*0, g), 1)

    def test_holm_monotone_and_ties(self):
        np.testing.assert_allclose(holm([.02, .01, .02, .8]), [.06, .04, .06, .8])
        with self.assertRaises(ValueError):
            holm([1.1])

    def test_ties_count_as_missing_not_repeated(self):
        v = np.array([[-1, 1, 0], [1, 1, 0]])
        pred = {k: v for k in lock.ARMS}
        d = dict(group=np.array([0, 0]), part=np.array(["leg", "leg"]),
                 prompt=np.array([3, 3]), source=np.array([9, 8]))
        p = paired(pred, np.array([[0, 1]]), d)["scores"]["Full"]
        same(p["correct"], [1, 0, 0])
        same(p["repeated"], [0, 1, 0])
        same(p["unanswered"], [0, 0, 1])
        q = singles(pred, np.array([-1, 1]), d["group"], d["prompt"], False)["scores"]["Full"]
        same(q["unanswered"], [0, 0, 2])
        same(q["macro"], [100, 50, 0])


if __name__ == "__main__":
    unittest.main()
