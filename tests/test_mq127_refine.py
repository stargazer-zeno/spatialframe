"""MQ127 synthetic tests for masks, coordinate fusion, billing and attribution.

Run python -B -m unittest discover -s tests -p 'test_mq127_refine.py' -v.
No saved predictions, images or external archives are used.
"""
from unittest import TestCase
from unittest.mock import Mock, patch
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq127_routes import clusters, fuse, quantize
from mq127_replay import extent, prediction, KEYS
from mq127_score import breakdown, panel
from mq127_audit import rebuild_cluster, transitions


def proposal(score, x, end, label="cup"):
    return dict(label=label, score=score, box=[x, 0, end, 10])


class CoordinateTests(TestCase):
    def setUp(self):
        self.mask = np.zeros((270, 480), np.uint8)
        self.b = [5.25, 7, 10, 28]
        self.r = dict(sha="photo", PT=self.b, F=self.b, Q=quantize(self.b), ask=True)

    def test_one_cell_and_last_boundary(self):
        self.mask[-1, -1] = 1
        self.assertEqual(extent(self.mask), [1916, 1076, 1920, 1080])
        self.mask[0, 0] = 1
        self.assertEqual(extent(self.mask), [0, 0, 1920, 1080])

    def test_shape_and_empty(self):
        self.assertIsNone(extent(self.mask))
        with self.assertRaises(ValueError):
            extent(self.mask.T)

    def test_all_components_and_exact_prompt(self):
        self.mask[5, 2] = self.mask[26, 60] = 1
        read = Mock(return_value=self.mask)
        boxes, full = prediction(self.r, self.b, read)
        read.assert_called_once_with(("photo", tuple(self.b)))
        self.assertTrue(full)
        self.assertEqual(boxes["M"], [8, 20, 244, 108])
        self.assertEqual(boxes["Q"], [4, 4, 12, 28])
        self.assertEqual(quantize(boxes["Q"]), boxes["Q"])

    def test_no_call_and_empty_keep_original(self):
        for ask in (True, False):
            read = Mock(return_value=self.mask)
            boxes, used = prediction(dict(self.r, ask=ask), self.b, read)
            self.assertFalse(used)
            self.assertEqual(read.call_count, int(ask))
            self.assertEqual(boxes, dict.fromkeys(KEYS, self.b))

    def test_missing_return_is_not_empty(self):
        with self.assertRaises(KeyError):
            prediction(self.r, self.b, {}.__getitem__)

    def test_missing_detector(self):
        row = dict(self.r, ask=False, PT=None, Q=None, F=None)
        boxes, used = prediction(row, None, {}.__getitem__)
        self.assertFalse(used)
        self.assertEqual(boxes, dict.fromkeys(KEYS))


class FusionTests(TestCase):
    def test_first_suppressing_seed_not_closest(self):
        raw = [proposal(.8, 3, 13), proposal(.6, 1.7, 11.7), proposal(.9, 0, 10)]
        groups, ambiguous = clusters(raw, "cup")
        self.assertEqual((list(map(len, groups)), ambiguous), ([2, 1], 1))
        self.assertAlmostEqual(fuse(groups[0])[0], .68)
        self.assertEqual(fuse(groups[1]), [3, 0, 13, 10])
        det = dict(raw=raw, boxes=[g[0][1] for g in groups])
        fused, n = rebuild_cluster(det, "cup", 0)
        self.assertEqual(n, 2)
        self.assertTrue(np.allclose(fused, fuse(groups[0])))

    def test_threshold_tie_clipping_and_rejections(self):
        raw = [proposal(.8, 0, 10), proposal(.8, -1, 7, " Cup "), proposal(.25, 30, 40),
               proposal(.99, -6, -1), proposal(.98, 5, 11, "bottle")]
        groups, amb = clusters(raw, "cup")
        self.assertEqual((len(groups), len(groups[0]), amb), (1, 2, 0))
        self.assertEqual(groups[0][0][1], [0., 0, 7, 10])
        self.assertAlmostEqual(fuse(groups[0])[2], 8.5)

    def test_reject_empty_keep_singleton(self):
        with self.assertRaises(ValueError):
            fuse([])
        self.assertEqual(fuse([(.9, [1, 2, 3, 4])]), [1, 2, 3, 4])


class ScoringTests(TestCase):
    def test_empty_slot_not_a_repair(self):
        rows = [dict(hand=h, paid=1, best=b, success=dict(PT=0, W5=0, M=1, Q=0, F=0))
                for h, b in [(1, .25), (0, .1), (1, .5)]]
        counts = breakdown(rows)
        self.assertEqual(counts["absent"]["joint"]["M"], 1)
        self.assertEqual(counts["quarter_to_half"]["n"], 1)
        self.assertEqual(counts["available"]["n"], 1)

    def test_pair_requires_partner(self):
        d = [dict(hand=1, success=dict.fromkeys(KEYS, 1)), dict(hand=0, success=dict.fromkeys(KEYS, 1))]
        d[0]["success"]["PT"] = 0
        with patch("mq126_score.bootstrap", return_value=[0., 0.]):
            a = panel([(0, 1)], d, {0: "p", 1: "p"})["changes"]["F-PT"]
        self.assertEqual((a["object"]["gain"], a["joint"]["gain"]), (1, 0))

    def test_exact_boundary_and_overlap(self):
        rows = [dict(hand=1, iou=dict(PT=.49, F=.5, W5=.55)), dict(hand=0, iou=dict(PT=0, F=1, W5=0))]
        total = transitions(rows, "F")
        self.assertEqual((total["n"], total["also_changed_W5"], total["min_abs_margin"]), (1, 1, 0.))
