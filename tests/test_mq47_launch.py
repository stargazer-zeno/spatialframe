"""MQ47 synthetic token, run-identity and cost controls.

Run unittest discovery with test_mq47*.py. No images, GPU or capture writes.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq47_inputs import bounds, summarize
from mq47_review import count, verify_blind, verify_cost
from mq34_views import specifications


class Budget(unittest.TestCase):
    def setUp(self):
        self.lengths = [18, 19, 30, 30]
        self.row = dict(i=1, pilot=True, lengths=self.lengths, visual=10,
                        **bounds(self.lengths, "lower", False, "plain"))

    def job(self, second):
        a = [[2, 1], [20, 1]]
        original = dict(question="Which foot is raised?", options=["A. Left", "B. Right"])
        specs, slots = specifications(original, "foot", dict(frame=a, question=second))
        return (1, {}, specs, slots)

    def test_same_positions_share_one_view_pair(self):
        r = count([self.row], [self.job([[2, 1], [20, 1]])], "smoke")
        self.assertEqual(r, dict(inputs=4, unpadded_tokens=97, longest=30))

    def test_distinct_positions(self):
        job = self.job([[2, 3], [20, 3]])
        self.assertEqual(count([self.row], [job], "full")["unpadded_tokens"], 157)
        self.row.update(bounds(self.lengths, "lower", False, "attire"))
        with self.assertRaises(ValueError):
            count([self.row], [job], "full")

    def test_original_hand_is_required(self):
        self.assertEqual(bounds(self.lengths, "hand", True, "plain")["inputs"], [4, 12])
        self.assertEqual(bounds(self.lengths, "hand", False, "plain")["inputs"], [2, 10])

    def test_mismatched_color_lengths(self):
        with self.assertRaises(ValueError):
            bounds([1, 1, 3, 4], "lower", False, "plain")

    def test_larger_than_pilot(self):
        result = summarize([self.row]*20+[dict(self.row, pilot=False, visual=12, longest=31)])
        self.assertEqual((result["longer"], result["more_visual"]), (1, 1))

    def test_bad_index_and_view(self):
        job = self.job([])
        with self.assertRaises(ValueError):
            count([dict(self.row, i=9)], [job], "full")
        job[2].reverse()
        with self.assertRaises(ValueError):
            count([self.row], [job], "full")
        job[2].reverse()
        job[3]["frame"] = 2
        with self.assertRaises(ValueError):
            count([self.row], [job], "full")

    @patch("mq47_review.identity", return_value={})
    def test_no_mode_or_branch_mix(self, _):
        seal = dict(kind="lower", mode="smoke", code={}, subject_verified=False, fallback="H",
                    files=[a+"_"+b+".npz" for a in ("frame", "question") for b in ("q4", "q8")])
        verify_blind(seal, "lower", "smoke")
        for kind, mode in (("hand", "smoke"), ("lower", "full")):
            with self.assertRaises(ValueError):
                verify_blind(seal, kind, mode)
        seal["files"].pop()
        with self.assertRaises(ValueError):
            verify_blind(seal, "lower", "smoke")

    def test_invalid_metrics(self):
        good = dict(inputs=10, inference_seconds=2., total_seconds=3., peak_bytes=10)
        verify_cost(good, 10)
        for bad in (dict(peak_bytes=float("nan")), dict(inputs=11), dict(total_seconds=1)):
            with self.assertRaises(ValueError):
                verify_cost({**good, **bad}, 10)
