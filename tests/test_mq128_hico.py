"""Synthetic cross-view checks for MQ128. No external models or archives.

Run python -B -m unittest discover -s tests -p 'test_mq128_hico.py' -v.
"""
import sys
from pathlib import Path
from unittest import TestCase
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq128_select import clusters, fuse, rerank, coverage
from mq128_replay import sides
from mq128_score import outcome, delta, summary
from mq128_audit import reconstruct


def det(c, b, label="baseball bat"):
    return dict(box=b, label=label, score=c)


class Detections(TestCase):
    def test_clip_before_merge_in_image_space(self):
        a = [det(.9, [-1, 0, 80, 70]), det(.6, [2, 1, 100, 90]),
             det(.25, [4, 1, 18, 16]), det(.5, [80, 0, 90, 1]), det(.8, [1, 1, 10, 15], "bat")]
        g = clusters(a, "baseball_bat", [80, 61])
        self.assertEqual((len(g), len(g[0])), (1, 2))
        np.testing.assert_allclose(fuse(g[0]), [.8, .4, 80, 61])

    def test_first_suppressor(self):
        a = [det(.8, [3, 0, 13, 10]), det(.6, [1.7, 0, 11.7, 10]), det(.9, [0, 0, 10, 10])]
        g = clusters(a, "baseball_bat", [14, 10])
        self.assertEqual([len(v) for v in g], [2, 1])

    def test_empty_and_invalid_size(self):
        self.assertEqual(clusters([], "mug", [5, 12]), [])
        with self.assertRaises(ValueError):
            clusters([], "mug", [5, 0])

    def test_fusion_when_wrist_unavailable(self):
        box = [0, 0, 20, 15]
        d = dict(boxes=[box], raw=[det(.9, box), det(.6, [1, 0, 21, 15])])
        ref = dict(name="baseball_bat", size=[60, 24])
        c = dict(picks=dict(pose={"P": 0}), enabled=False, regions=dict(pose=[]))
        b, v, t, _, _, p, w = reconstruct(d, ref, c)
        self.assertEqual((v, t, p, w), (0, 0, 0, 0))
        self.assertEqual(b["P"], box)
        self.assertAlmostEqual(b["F"][0], .4)


class Selection(TestCase):
    def setUp(self):
        self.picks = dict(P=2, F=0, O=3, N=1, G=2)
        self.scores = [8., 6., 4., 6., 12.]

    def test_unselected_or_opposite_excluded(self):
        self.assertEqual(rerank(self.picks, [1, -1, -1, 0, -1], self.scores), (1, 1))

    def test_tie_priority(self):
        self.assertEqual(rerank(self.picks, [1, -1, -1, -1, -1], self.scores), (1, 2))
        self.scores[2] = 6.
        self.assertEqual(rerank(self.picks, [1, -1, -1, -1, -1], self.scores), (2, 2))

    def test_no_support_or_no_vote(self):
        self.assertEqual(rerank(self.picks, [], self.scores), (2, 0))
        self.assertEqual(rerank(self.picks, [-1]*5, []), (2, 0))
        self.assertEqual(rerank(self.picks, [1, 1, 0, 1, 1], self.scores), (2, 0))
        self.assertEqual(rerank({"P": None}, [], []), (None, 0))

    def test_no_pooled_fallback(self):
        row = dict(top=1, slot=0)
        self.assertEqual(sides(row, -1), dict(Top=1, P=-1, F=-1, W5=-1))
        self.assertEqual(sides(row, 1), dict(Top=1, P=1, F=1, W5=1))
        with self.assertRaises(ValueError):
            sides(row, 0)

    def test_coverage_counts_fallback_fusion(self):
        row = dict(name="cup", state=2, candidates=1, eligible=False, slot=0, p=0, w=0,
                   alternatives=0, boxes=dict(P=[1]*4, F=[2]*4))
        d = coverage([row])
        self.assertEqual((d["fused"], d["fused_wrist"], d["fallback"]), (1, 0, 1))


class Metrics(TestCase):
    def test_missing_or_boundary(self):
        gt = [0, 0, 10, 10]
        self.assertEqual(outcome(None, gt, 1, 1), ((0, 1, 0), 0.))
        self.assertEqual(outcome([0, 0, 5, 10], gt, 1, -1), ((1, 0, 0), .5))
        self.assertEqual(outcome(gt, gt, 1, 1), ((1, 1, 1), 1.))

    def test_gains_and_harms_are_separate(self):
        self.assertEqual(delta([1, 0, 0], [0, 1, 0]), dict(gain=1, harm=1, net=0))

    def test_panel_uses_full_denominator_and_noun_groups(self):
        gt = [0, 0, 10, 10]
        miss = [20, 20, 30, 30]
        rows = []
        for i, name in enumerate(("cup", "cup", "bat")):
            boxes = dict(Top=miss, P=miss, F=gt if i == 0 else miss, W5=miss)
            a = dict.fromkeys(boxes, 1)
            rows.append((dict(name=name, boxes=boxes, slot=int(i > 0)), dict(q4=a, q8=a), gt, 1))
        old = dict(wrist=dict(pose=dict.fromkeys(("F", "P"), dict(count=[0, 3, 0]))))
        d = summary(rows, 3, 2, dict(q4=old, q8=old))
        v = d["models"]["q4"]["changes"]["F"]
        self.assertAlmostEqual(d["iou"]["F"]["mean"], 1/3)
        self.assertEqual(v["by_noun"]["cup"]["n"], 2)
        self.assertEqual(v["route"]["fallback"]["joint"]["gain"], 1)
        self.assertEqual(v["joint"]["min_delete_net"], 0)
