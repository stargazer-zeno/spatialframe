"""Synthetic route, accounting, missing-mask and paired tests for MQ126.

Run python -B -m unittest discover -s tests -p 'test_mq126_pool.py' -v.
The fixtures are independent of VISOR and OpenCV.
"""
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq126_routes import consensus, weights, schedule
from mq126_replay import alternative, metrics
from mq126_score import classify, observation, counts, ceiling, empty
from mq126_audit import replay


class Selectors(TestCase):
    def setUp(self):
        self.paid = (0, -1, 1)
        self.row = dict(plans={"U": {"rank": 1}}, B=[1, -1, -1, 1], selected=[0, 1, 3],
                        support=[.25, .5, .75, 1.])

    def test_unanimous_only(self):
        idx = dict(P=0, N=1, G=1, O=1)
        self.assertEqual(consensus(idx), 1)
        for k in "NGO":
            self.assertEqual(consensus(dict(idx, **{k: 0})), 0)
        self.assertIsNone(consensus(dict.fromkeys(idx)))

    def test_recap_in_new_order(self):
        rows = [{"plans": {"U": dict(ask=True, margin=1)}} for _ in range(321)]
        rows[-1]["plans"]["U"]["margin"] = 0
        self.assertEqual(schedule(rows, "U"), dict(asked=321, charged=320))
        self.assertEqual([i for i, r in enumerate(rows) if not r["plans"]["U"]["cap"]], [319])

    def test_k_own_vote_and_unused_fee(self):
        alt = alternative(self.row, self.paid, "K")
        self.assertEqual(alt, (1, -1, 1))
        ledger = metrics([self.row], [dict(PT=self.paid, K=alt)], "K")
        self.assertEqual((ledger["superseded"], ledger["cost"]), (1, 1))
        self.row["B"][1] = 1
        self.assertEqual(alternative(self.row, self.paid, "K"), self.paid)
        with self.assertRaises(ValueError):
            metrics([self.row], [dict(PT=self.paid, K=alt)], "K")

    def test_no_hand_no_change(self):
        for paid in ((None, 0, 0), (0, 0, 1)):
            for k in ("K", "W", "W5"):
                self.assertEqual(alternative(self.row, paid, k), paid)

    def test_w5_excludes_unselected_and_opposite_slot(self):
        self.assertEqual(alternative(self.row, self.paid, "W5"), (1, -1, 1))
        self.assertEqual(alternative(self.row, self.paid, "W"), (2, -1, 1))
        self.row["support"][2] = .5
        self.assertEqual(alternative(self.row, self.paid, "W")[0], 1)
        self.row["support"][0] = .5
        self.assertEqual(alternative(self.row, self.paid, "W"), self.paid)

    def test_support_includes_unselected_boxes(self):
        b = [[0, 0, 2, 1], [1, 0, 3, 1], [10, 0, 12, 1]]
        self.assertEqual(weights(b, [dict(P=p) for p in (1., .75, .25)]),
                         [1.25, .75+1/3, .25])

    def test_independent_replay_bound_to_own_mask(self):
        r = dict(selected=dict(P=0, N=1, G=1, O=1),
                 boxes=[[0, 0, 1, 1], [2, 0, 4, 1]], features=[dict(P=.8), dict(P=.5)])
        out = replay(r, ([1, -1], {0: -1, 1: 1}, {}), dict(PT=True, U=True))
        self.assertEqual(out["U"], [1, 1, 1])
        self.assertEqual(out["K"], [1, -1, 1])


class Outcomes(TestCase):
    def test_mutually_exclusive(self):
        self.assertEqual(classify(set(), {0}, False, True), ("no_target", "exhausted"))
        self.assertEqual(classify({2}, {0}, False, True), ("unselected", "missing_S"))
        self.assertEqual(classify({0, 2}, {0}, True, True), ("contact", "new_B"))
        self.assertEqual(classify({0}, {0}, False, True), ("contact", "exhausted"))
        self.assertEqual(classify({2}, {0}, False, False), ("unselected", "exhausted"))

    def test_missing_mask_is_only_optimistic(self):
        boxes = [[0, 0, 2, 2], [8, 8, 10, 10]]
        r = dict(regions=dict(same=boxes), boxes=boxes, B=[-1, 1], selected=[0])
        flags = dict.fromkeys(("PT", "K", "W5", "U", "W"), [0, -1, 0])
        args = (r, flags, dict(box=boxes[1]), dict(hands=boxes), -1,
                dict(plans={"P": dict(rank=0)}), dict(actions=dict(PS=[1, -1], PB=[0, -1], PT=[0, -1])))
        first = observation(*args)
        self.assertEqual(first["status"], ("unselected", "missing_S"))
        self.assertFalse(any(j for _, _, j in first["opts"]["measured"]))
        self.assertIn((1, 1, 1), first["opts"]["optimistic"])
        r["B"][1] = -1
        second = observation(*args)
        self.assertTrue(second["same_B"])
        self.assertIn((0, 1, 1), second["opts"]["measured"])

    def test_pair_cost_counts_both_questions(self):
        ok = empty()
        ok["opts"]["old"].add((1, 1, 1))
        data = [ok, ok, empty()]
        self.assertEqual(ceiling([(0, 1), (0, 2)], data, "old"),
                         dict(joint=1, minimum_cost=2, zero_cost=0))

    def test_paired_changes_fixed_denominator(self):
        data = [empty() for _ in range(4)]
        data[0]["flags"]["K"] = (1, 1, 1)
        data[1]["flags"]["PT"] = (1, 1, 1)
        data[2]["flags"]["PT"] = data[2]["flags"]["K"] = (1, 1, 1)
        with patch("mq126_score.bootstrap", return_value=[0., 0.]):
            _, changes = counts([(0, 2), (1, 3)], data, ["a", "b"])
        c = changes["K-PT"]["joint"]
        self.assertEqual((c["gain"], c["loss"], c["improved"], c["leave_out"]), (1, 0, 1, [0, 1]))
