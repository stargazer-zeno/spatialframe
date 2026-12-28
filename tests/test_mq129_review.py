"""MQ129 synthetic review and negative controls. Run via unittest discovery."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq129_select import hands, risk, rank, redirect, FIELDS
from mq129_score import matched, tally, main
from mq129_audit import random_check
from mq122_replay import one


class ReviewTests(unittest.TestCase):
    def test_hand_confidence(self):
        pts = [[0, 0, 0] for _ in range(133)]
        pts[9] = [1, 1, .51]
        pts[10] = [10, 0, 1.2]
        for j in range(5):
            pts[91+j] = [1, 2, .8]
            pts[112+j] = [3, 4, 1.1]
        pts[95][1] = -1
        np.testing.assert_allclose(hands(pts, (10, 10)), [.51, 1.1])

    def test_single_knee_ankle(self):
        pts = [[1, 1, 0] for _ in range(133)]
        for j, q in enumerate([.8, .3, .62, .9]):
            pts[13+j][2] = q
        r = dict(part="leg", kind="single", code="other", vote=-1)
        self.assertEqual(risk(r, None, pts, [20, 30], "", [], None), -.62)

    def test_mirrored_geometry(self):
        r = dict(part="leg", kind="geometry", code="straight", vote=-1, h=-1)
        obs = np.zeros((2, len(FIELDS)))
        obs[1, FIELDS.index("bend")] = 15
        self.assertEqual(risk(r, obs, None, None, "", [], None), -.5)
        r["vote"] = 1
        with self.assertRaises(ValueError):
            risk(r, obs, None, None, "", [], None)

    def test_stratified_ties(self):
        kinds = np.array(["geometry"]*5+["single"]*3+["original"])
        scores = np.array([0, 1, 1, 0, -1, -3, -2, -5, np.nan])
        mask, edges = rank(kinds, scores)
        self.assertEqual(list(np.flatnonzero(mask)), [1, 6])
        self.assertEqual(edges["geometry"], dict(tied=2, used=1))
        scores[5] = np.nan
        with self.assertRaises(AssertionError):
            rank(kinds, scores)

    def test_direct_and_original_cost_on_tie(self):
        for h, xy in [(0, []), (-1, [[3, 2], [4, 5]])]:
            r = redirect(dict(i=3, h=h, kind="geometry", vote=1), xy)
            vote, cost = one(r, dict(i=3, kind=r["kind"], margins=[[2, -2]]*3,
                                     tiles=1, tokens=[300, 400]))
            self.assertEqual(vote, [0]*3)
            self.assertEqual(cost, (700, 2, 2 if h else 1))
            with self.assertRaises(ValueError):
                redirect(r, xy)

    def test_quota_and_zeros(self):
        metric = np.array([1, -1, 0, -1, 0])
        ix = [np.array([0, 1, 2]), np.array([3]), np.array([4])]
        chosen = np.array([True, False, False, False, True])
        a = matched(metric, list(zip(ix, [1, 0, 1])), chosen)
        b = random_check(metric, ix, chosen)
        self.assertEqual(b, dict(actual=1, mean=0., tail_ge=.33333333))
        self.assertEqual({k: a[k] for k in b}, b)

    def test_found_is_not_fixed(self):
        d = dict(M=np.ones((2, 3)), All=np.array([[-1, 1, 0], [0, 1, -1]]),
                 All_bill=np.ones((2, 5)))
        r = tally(d, np.array([-1, 1]), np.ones(2, bool))
        self.assertEqual(r["wrong"], [1, 1, 1])
        self.assertEqual(r["gain"], [1, 0, 0])
        self.assertEqual(r["harm"], [1, 0, 1])
        self.assertEqual(r["net"], [0, 0, -1])

    def test_no_labels_after_failed_lock(self):
        with patch("mq129_score.frozen", side_effect=ValueError), patch("mq129_score.answers") as labels:
            with self.assertRaises(ValueError):
                main(*([None]*6))
            labels.assert_not_called()
