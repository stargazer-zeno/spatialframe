"""MQ105 synthetic tests for crop, routing, independent counts and contact pairing.

python -B -m unittest discover -s tests -p 'test_mq105*.py' -v
No GPU, model, photographs or training archive required.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq105_prepare import matched, choices, requests
from mq105_capture import region
from mq105_contact import opposite
from mq105_score import decode, policies
from mq105_check import random_net


class Probe(unittest.TestCase):
    def test_order_and_point_match(self):
        xy = [[5, 5], [30, 20]]
        self.assertTrue(matched(xy, [[4, 6], [31, 22]], [100, 100]))
        self.assertFalse(matched(xy, xy[::-1], [100, 100]))
        self.assertFalse(matched(xy, [[6, 6], [36, 26]], [100, 100]))
        self.assertFalse(matched(xy, [], [100, 100]))

    def test_near_but_not_distinct(self):
        self.assertFalse(matched([[0, 0], [1, 1]], [[1, 1], [2, 2]], [100, 100]))

    def test_crop_includes_both_candidates(self):
        for xy in ([[0, 0], [5, 8]], [[90, 19], [99, 39]], [[20, 8], [90, 21]]):
            x, y, u, v = region([100, 40], xy)
            self.assertTrue(all(0 <= x <= a < u <= 100 and 0 <= y <= b < v <= 40 for a, b in xy))
            self.assertEqual((x, y, u, v), region([100, 40], xy[::-1]))

    def test_track_requires_recovery_or_preservation(self):
        track = dict(preserved=False, recovery=False, left_index=1)
        d = dict(original="left", choices=dict(track=track))
        a = dict(track=[[4, 4], [20, 5]])
        self.assertEqual(choices(True, d, a), ("left", [], None))
        track["recovery"] = True
        self.assertEqual(choices(True, d, a), ("left", a["track"], 1))

    def test_frozen_routes_ignore_hidden_fields(self):
        rows = [dict(i=i, part=k, matched=i == 0, h=int(i != 4), alt_h=-1,
                     confidence=5-i, votes=[1, -1 if i < 3 else 1])
                for k in ("hand", "foot", "leg") for i in range(5)]
        requests(rows)
        changed = [dict(r, target=-1, zoom=1) for r in rows]
        requests(changed)
        for name in ("identity", "agent", "margin", "random"):
            self.assertEqual([r[name] for r in rows], [r[name] for r in changed])
        for k in ("hand", "foot", "leg"):
            group = [r for r in rows if r["part"] == k]
            self.assertEqual([sum(r[key] for r in group) for key in ("agent", "margin", "random")], [2]*3)
            self.assertTrue(group[0]["identity"])
            self.assertFalse(any(group[i][key] for key in ("agent", "margin", "random") for i in (0,4)))

    def test_replacement_does_not_read_unrequested_predictions(self):
        a = dict(E=np.array([1, 1, -1, 1, 1]), restore=np.array([-1, 1, -1, 1, 1]),
                 zoom=np.array([1, -1, 1, -1, 0]), full=np.array([1, 1, -1, -1, -1]))
        ix = np.arange(5)
        flags = dict(pair=ix > 0, recovered=ix == 0, identity=ix == 1, eligible=ix > 1,
                     agent=(ix == 2) | (ix == 4), margin=ix == 3, random=ix == 4)
        r = policies(a, flags)
        self.assertEqual(r["agent"].tolist(), [-1, -1, 1, 1, 1])
        self.assertEqual(r["control"].tolist(), [-1, -1, -1, 1, -1])
        self.assertEqual(r["margin"].tolist(), [-1, -1, -1, -1, 1])
        with self.assertRaises(ValueError):
            policies(a, dict(flags, agent=ix == 1))

    def test_logit_order_and_side(self):
        r = dict(i=4, E=1, h=0, alt_h=-1, recovered=True)
        up = [0.]*8 + [2., 2.]
        down = [0.]*6 + [2., 2., 0., 0.]
        raw = dict(i=4, arms=["restore"], views=2, tiles=1, tokens=[300, 300], logits=[up, down])
        self.assertEqual(decode([r], [raw])["restore"].tolist(), [-1])
        self.assertEqual(decode([r], [dict(raw, logits=[up, up])])["restore"].tolist(), [0])
        for bad in ([], [raw, raw], [dict(raw, i=6)], [dict(raw, arms=["zoom"])]):
            with self.assertRaises(ValueError):
                decode([r], bad)

    def test_cost_mismatch(self):
        r = dict(i=0, E=1, h=1, recovered=False)
        raw = dict(i=0, arms=["full", "zoom"], views=4, tiles=1,
                   tokens=[300, 300, 300, 302], logits=[[0.]*10]*4)
        with self.assertRaises(ValueError):
            decode([r], [raw])

    def test_random_reference_by_enumeration(self):
        values = [1, 1, -1, 0, 0, 0]
        for n in range(7):
            expected = Counter(sum(p) for p in combinations(values, n))
            self.assertEqual(random_net(2, 1, 3, n), expected)
        with self.assertRaises(ValueError):
            random_net(1, 1, 1, 4)

    def test_pairing_no_clip_reuse_or_cross_person(self):
        def row(person, clip, answer):
            return dict(video=7, person=person, clip=clip, classes=["obj"]*2,
                        targets=[dict(name="cup"), dict(name="jar")], order=1,
                        near=[1, -1], horizontal=[1, -1], gold=[answer, -answer])
        rows = [row(1, 1, -1), row(1, 1, 1), row(2, 2, 1), row(1, 3, 1)]
        self.assertEqual(opposite(rows, range(3)), [])
        self.assertEqual(opposite(rows, range(4)), [((0, 0), (3, 0))])
