"""Synthetic MQ134 routing, identity, intervention and uncertainty tests.

Run python -B -m unittest discover -s tests -p 'test_mq134*.py' -v.
All synthetic landmarks use original frame pixels, without any dataset.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq134_select import observe, target_link
from mq134_lock import decide, selection_masks
from mq134_score import panel, main
from mq134_audit import check_link, sign_check


def example():
    frame, crop = np.zeros((2, 133, 3))
    frame[15] = (200, 500, .9)
    crop[15] = (204, 500, .9)
    crop[16] = (125, 300, .9)
    box = [80, 250, 240, 550]
    raw = dict(det={"person": [dict(box=box, score=.8, label="person")]},
               boxes=[[0, 0, 400, 600], box], joints=[frame.tolist(), crop.tolist()])
    return "Which leg is raised?", "leg", dict(noun=None, cue="plain"), raw, (400, 600)


def roster():
    return dict(eligible=np.array([True, True, True, False]),
                active=np.array([True, True, False, False]),
                safe=np.array([True, False, False, False]),
                vote=np.array([-1, 1, 0, 0]),
                route=np.array(["single", "restored", "direct", "geometry"]))


class CropTests(unittest.TestCase):
    def test_ankles_suffice_even_with_missing_knees(self):
        row = observe(*example())
        self.assertEqual((row["index"], row["vote"], row["alt"]), (1, 1, 0))
        self.assertEqual(row["target"], "same")

    def test_height_uses_frame_not_crop(self):
        args = example()
        args[3]["joints"][1][16][1] = 485
        row = observe(*args)
        self.assertEqual(row["outcome"], "below_cut")
        self.assertEqual(row["vote"], 0)

    def test_reject_remeasuring_full_frame(self):
        args = example()
        args[3]["joints"][0][16] = [125, 300, .9]
        with self.assertRaises(ValueError):
            observe(*args)

    def test_box_order_guard(self):
        args = example()
        args[3]["boxes"][1] = [80, 250, 245, 550]
        with self.assertRaises(ValueError):
            observe(*args)

    def test_missed_crop_remains_charged(self):
        q, p, req, raw, size = example()
        raw["det"]["person"].clear()
        raw["boxes"].pop()
        raw["joints"].pop()
        v = observe(q, p, req, raw, size)
        self.assertEqual((v["vote"], v["categories"], v["reason"]), (0, 1, "no_person"))

    def test_no_rule_for_depth(self):
        _, p, req, raw, size = example()
        r = observe("Which leg is in front?", p, req, raw, size)
        self.assertFalse(r["allowed"])
        self.assertEqual(r["outcome"], "no_rule")

    def test_same_side_conflict_tie_and_displacement(self):
        a, b = np.zeros((2, 133, 3))
        a[13] = [100, 100, .5]
        for x, y, state in [(101, 200, "same"), (110, 101, "conflict"),
                            (99, 101, "unknown"), (170, 200, "moved")]:
            b[13], b[14] = [x, 100, .5], [y, 100, .5]
            row = target_link(a, b, (300, 300), "leg")
            self.assertEqual(row[0], state)
            self.assertEqual(row[1], check_link(a, b, (300, 300), "leg"))

    def test_foot_anatomical_indices_and_missing_peer(self):
        a, b = np.zeros((2, 133, 3))
        a[22] = b[22] = [200, 90, .9]
        self.assertEqual(target_link(a, b, (300, 300), "foot")[0], "unknown")
        b[19] = [100, 90, .9]
        self.assertEqual(target_link(a, b, (300, 300), "foot")[0], "same")
        a[18] = [120, 95, .9]
        self.assertEqual(target_link(a, b, (300, 300), "foot")[0], "unknown")

    def test_fixed_scope_and_fallback(self):
        d = roster()
        base = np.array([[1, 1], [-1, -1], [1, 1], [-1, -1]])
        v = decide(d, base, -base, np.ones_like(base))
        self.assertEqual(v["G"][:, 0].tolist(), [-1, 1, 1, -1])
        self.assertEqual(v["B"][:, 0].tolist(), [1, 1, 1, -1])
        self.assertEqual(v["C"][:, 0].tolist(), [-1, -1, 1, -1])
        self.assertEqual(v["Qm"][:, 0].tolist(), [-1, 1, 1, -1])
        self.assertEqual(v["Q"][:, 0].tolist(), [-1, 1, -1, -1])
        self.assertFalse(any(m[-1] for m in selection_masks(d).values()))

    def test_outside_mask(self):
        d = roster()
        d["active"][-1] = True
        v = np.ones((4, 2), int)
        with self.assertRaises(ValueError):
            decide(d, v, v, v)

    def test_no_labels_before_pin(self):
        with patch("mq134_score.answers") as fn:
            with self.assertRaises(FileNotFoundError):
                main(Path("."), Path("."), Path("absent-mq134-run"), "unverified", Path("unused"))
            fn.assert_not_called()

    def test_joint_failures_vs_individual_losses(self):
        base = np.array([[0, 0], [1, 0], [0, 1]], bool)
        rows = decide(roster(), np.ones((4, 2), int), np.ones((4, 2), int), np.ones((4, 2), int))
        v = {k: base for k in rows}
        v["G"] = np.array([[1, 1], [0, 0], [0, 1]], bool)
        t = panel(v, np.array([0, 0, 0]), np.array([1, 1, 2]))
        c = t["comparisons"]["G-M"]
        self.assertEqual((c["gain"], c["harm"]), ([1, 1], [1, 0]))
        self.assertEqual((c["new_joint_failure"], c["repaired_joint_failure"]), (1, 1))
        self.assertEqual(c["pp"], [0, 25])
        self.assertIsNone(c["ci95"])

    def test_no_support(self):
        self.assertEqual(panel({}, []), dict(n=0, groups=0))

    def test_sign_test_counts_components(self):
        diff = np.ones((6, 2), bool)
        values = sign_check(dict(G=diff, M=~diff), np.repeat(np.arange(3), 2))
        self.assertEqual(values["nonzero_groups"], 3)
        self.assertEqual(values["two_sided_p"], .25)
