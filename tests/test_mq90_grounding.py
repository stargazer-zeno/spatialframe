"""Synthetic MQ90 fallback, filtering, pairing and training-screen checks.

python -B -m unittest discover -s tests -p 'test_mq90_grounding.py' -v
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq90_auto as auto
from mq90_rules import alternatives, decide, vote
from mq90_inputs import route
from mq90_check import geometry, gates
from mq90_score import paired, hurdle, screen
from mq90_replay import candidates, choose

LEFT, RIGHT = (0, 2, 4, 4), (6, 2, 10, 4)
POINTS = [(2, 3), (8, 3)]
PERSON = (0, 0, 10, 10)


class Rules(unittest.TestCase):
    def test_point_order(self):
        self.assertEqual(vote(POINTS, RIGHT), 1)
        self.assertEqual(vote(POINTS[::-1], RIGHT), -1)

    def test_box_distance_precedes_center(self):
        self.assertEqual(vote([(1, 1), (5, 4.1)], (0, 0, 10, 4)), -1)

    def test_both_inside(self):
        self.assertEqual(vote(POINTS, PERSON), 0)
        self.assertEqual(vote(POINTS, (0, 0, 9, 9)), -1)

    def test_distinct_boxes(self):
        obs = decide(PERSON, POINTS, [RIGHT, LEFT, RIGHT], RIGHT, True)
        self.assertEqual((obs["T"], obs["P"], obs["U"], obs["boxes"]), (1, 0, 0, 2))
        self.assertTrue(obs["opposite"] and obs["split"])

    def test_missing_target(self):
        self.assertEqual(decide(PERSON, POINTS, [LEFT], None, True)["U"], 0)
        with self.assertRaises(ValueError):
            decide(PERSON, POINTS, [LEFT], RIGHT, True)

    def test_reverse_candidates(self):
        p = (0, 0, 6, 7)
        self.assertEqual(alternatives(p, POINTS, [RIGHT, LEFT])[:2], (-1, 0))
        self.assertEqual(alternatives(p, POINTS, [LEFT, RIGHT])[:2], (-1, 0))

    def test_unanimity_abstention(self):
        self.assertEqual(alternatives(PERSON, POINTS, [RIGHT, PERSON])[1], 0)
        self.assertEqual(alternatives(PERSON, POINTS, [LEFT, (1, 0, 5, 4)])[1], -1)

    def test_route_boundary(self):
        self.assertEqual(route([[2, 4, .5], [5, 5, .5]], [10, 10]), (3, 1))
        self.assertEqual(route([[2, 4, .5], [2, 5, .5]], [10, 10]), (2, 0))
        self.assertEqual(route([[2, 4, .5], [10, 5, .9]], [10, 10]), (-1, 0))

    def test_half_overlap(self):
        half = (0, 2, 2, 4)
        v = dict(size=[10, 10], wrists=[[2, 3, .5], [8, 3, .5]], pool=[half, LEFT],
                 obj=LEFT, person=PERSON)
        self.assertFalse(geometry(v)["far"])
        self.assertFalse(decide(PERSON, POINTS, v["pool"], LEFT, True)["far"])


def detection(b, score=.9, label="ice cream"):
    return dict(box=b, score=score, label=label)


class Detection(unittest.TestCase):
    def test_threshold_and_nms(self):
        rows = [detection(LEFT), detection(LEFT, .8), detection(RIGHT, .25), detection(RIGHT, .6, "ice")]
        self.assertEqual(candidates(rows, "ice_cream", [10, 10]),
                         ([LEFT], {"duplicate": 1, "score_or_label": 2}, 0))

    def test_top_score_tie(self):
        boxes, _, top = candidates([detection(RIGHT), detection(LEFT)], "ice_cream", [10, 10])
        self.assertIsNone(top)
        self.assertEqual(choose(PERSON, POINTS, boxes, top, True)["S"], 0)

    def test_no_pair_no_detection(self):
        empty = dict(S=0, P=0, U=0, votes=[])
        self.assertEqual(choose(PERSON, POINTS, [], None, True), empty)
        self.assertEqual(choose(PERSON, POINTS, [LEFT], 0, False), empty)

    def test_selector_scope(self):
        self.assertEqual(auto.opportunity([1, -1], 1, -1, -1), dict(rescue=False, rerank=True))
        self.assertEqual(auto.opportunity([1], 1, -1, 1), dict(rescue=True, rerank=False))
        self.assertFalse(auto.opportunity([1, -1], 0, -1, 1)["rerank"])


def cases():
    out = {}
    for name in ("transfer", "crossed"):
        models = {}
        for key in ("q4", "q8"):
            full = {k: dict(net=8 if name == "transfer" else 0, min_delete_net=1)
                    for k in ("TL", "TP", "SL", "UL", "PL")}
            models[key] = dict(full=full, upper=dict(rerank=dict(n=8, groups=4)))
        out[name] = dict(models=models, support=dict(opposite=dict(n=8, groups=4)))
    return out


class TrainingDecision(unittest.TestCase):
    def test_macro_and_delete(self):
        g = ["bag", "toy", "bag", "bag", "bag"]
        u, v = np.array([1, -1, 1, 1, 1]), np.array([-1, 1, -1, -1, -1])
        r = paired(u, v, np.ones(5), g)
        self.assertEqual((r["macro_pp"], r["min_delete_net"], r["net"]), (0., -1, 3))

    def test_selection_bound(self):
        self.assertFalse(hurdle(7, 0, 8)["attainable"])
        self.assertEqual(hurdle(8, 11, 8)["min_harms_to_avoid_if_all_gains"], 11)

    def test_either_gate(self):
        x = cases()
        self.assertTrue(screen(x)["allow_detector"])
        x["transfer"]["models"]["q8"]["full"]["TL"]["min_delete_net"] = 0
        self.assertTrue(screen(x)["allow_detector"])
        x["transfer"]["support"]["opposite"]["groups"] = 3
        self.assertEqual(screen(x), gates(x))
        self.assertFalse(screen(x)["allow_detector"])

    def test_stress_veto(self):
        x = cases()
        x["crossed"]["models"]["q4"]["full"]["TL"]["net"] = -1
        x["transfer"]["models"]["q8"]["full"]["TP"]["net"] = 0
        self.assertFalse(screen(x)["allow_detector"])

    def test_no_reordering_budget(self):
        x = cases()
        a = x["transfer"]["models"]["q8"]
        a["upper"]["rerank"]["n"] = 7
        self.assertFalse(auto.screen(x)["stop_local"])
        for k in "SPU":
            a["full"][k+"L"]["net"] = 7
        self.assertTrue(auto.screen(x)["stop_local"])
        a["upper"]["rerank"]["n"] = 8
        self.assertFalse(auto.screen(x)["stop_local"])


if __name__ == "__main__":
    unittest.main()
