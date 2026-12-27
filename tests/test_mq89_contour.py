"""Synthetic geometry, leakage, grouping and stop checks for MQ89.

python -B -m unittest discover -s tests -p 'test_mq89_contour.py' -v
"""
import sys
from pathlib import Path
import unittest
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq89_geometry as geo
from mq89_check import variants, verify_counts, ceiling
from mq89_replay import automatic_gates
from mq89_score import screen
from mq89_stats import compare, first, doubles, questions, quartets, clusters, bootstrap


def fixture():
    rows = [dict(person=p, fold=f, gold=[-1, 1], video=p+"v", clip=1, file=str(i))
            for i, (p, f) in enumerate(zip("aabc", [0, 0, 0, 0]))]
    pred = {}
    for i, r in enumerate(rows):
        for j, g in enumerate(r["gold"]):
            pred[i, j] = dict(A=g if i in (0, 1) else -1, B=g if i == 2 else 0)
    return rows, pred


class Masks(unittest.TestCase):
    def test_isolated_pixel_and_line(self):
        target = np.zeros(geo.GRID, np.uint8)
        target[0, 0] = 1
        target[-1, 5:11] = 1
        k, (r, c, v) = geo.simple(target)
        self.assertEqual(k, 2)
        self.assertTrue(np.array_equal(target, c) and np.array_equal(v, c))
        self.assertGreater(r.sum(), c.sum())

    def test_connectivity_and_concavity(self):
        m = np.zeros(geo.GRID, np.uint8)
        m[1:8, 1] = m[7, 1:8] = m[8, 8] = 1
        n, (r, c, v) = geo.simple(m)
        self.assertEqual(n, 1)
        self.assertTrue(np.array_equal(r, c))
        self.assertTrue(m.sum() < v.sum() < c.sum())

    def test_disconnected_boxes_overlap(self):
        polys = [[[0, 0], [40, 0], [0, 40]], [[20, 20], [60, 20], [20, 60]]]
        n, mask = geo.parts(dict(segments=polys))
        self.assertEqual(n, 2)
        self.assertEqual(mask[6, 6], 1)
        self.assertEqual(mask[13, 0], 0)

    def test_collapsed_rounded_polygon(self):
        n, k, (b, p, *_rest) = geo.reference(
            dict(segments=[[[4, 4], [5, 4], [4, 5]], [[2, 3]]]))
        self.assertEqual((n, k), (1, 1))
        self.assertTrue(np.array_equal(b, p))

    def test_hole_and_two_islands(self):
        target = np.zeros(geo.GRID, np.uint8)
        target[4:30, 4:30] = 1
        target[8:12, 8:12] = 0
        target[8:12, 40:60] = 1
        n, (r, c, v) = geo.simple(target)
        self.assertEqual(n, 2)
        self.assertTrue(v[9, 9] and r[9, 33] and not c[9, 33])
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip((r, c, v), variants(target))))

    def test_empty(self):
        m = np.zeros(geo.GRID, np.uint8)
        n, masks = geo.simple(m)
        self.assertEqual(n, 0)
        self.assertTrue(all(not v.any() for v in masks))
        self.assertEqual(geo.decision([1, 1], [0, 0, 0], -1), -1)

    def test_radius_and_distance_transform(self):
        a = np.zeros(geo.GRID, np.uint8)
        a[0, 0] = a[-1, -1] = 1
        b = np.zeros_like(a)
        b[:3, :3] = 1
        hands, objects = (a, b), (a, b, a | b, a & 0)
        data = geo.measure(hands, objects, geo.dilation())
        verify_counts(data, hands, objects)
        self.assertEqual(data["values"][0][2], 9)

    def test_fractions_not_total_area(self):
        self.assertEqual(geo.decision([100, 4], [11, 7, 2], -1), 1)
        self.assertEqual(geo.decision([100, 4], [11, 50, 2], -1), -1)
        self.assertEqual(geo.decision([100, 4], [11, 50, 2], 0), 0)

    def test_repair_direction(self):
        a, b = np.zeros(geo.GRID, np.uint8), np.zeros(geo.GRID, np.uint8)
        a[5, :5] = b[5, 3:10] = 1
        _, (_, _, _, s, overlap, union) = geo.predicted(a, b)
        self.assertEqual((s.sum(), overlap.sum(), union.sum()), (5, 2, 10))


class Grouping(unittest.TestCase):
    def test_first(self):
        r, _ = fixture()
        self.assertEqual(first(r, [3, 2, 1, 0]), [0, 2, 3])

    def test_question_and_frame(self):
        r, p = fixture()
        q = compare(r, p, questions(range(4), r), ["AB"])
        d = compare(r, p, doubles(range(4)), ["AB"])
        self.assertEqual(q["hits"], dict(A=6, B=2))
        self.assertEqual(d["hits"], dict(A=2, B=1))
        self.assertEqual(d["changes"]["A-B"]["omit"], [-1, 2])
        self.assertEqual(d["changes"]["A-B"]["participants"], [1, 1, 1])

    def test_shared_person(self):
        blocks = clusters([{"a", "b"}, {"b", "c"}, {"d", "e"}, {"a", "c"}])
        self.assertEqual(sorted(map(len, blocks)), [1, 3])
        r, p = fixture()
        result = compare(r, p, quartets([(0, 2), (1, 3)]), ["AB"], connected=True)
        self.assertEqual(result["changes"]["A-B"]["omit_component"], [0])

    def test_fold_guard(self):
        r, p = fixture()
        r[2]["fold"] = 1
        with self.assertRaises(ValueError):
            compare(r, p, quartets([(0, 2)]), ["AB"])

    def test_interval(self):
        self.assertEqual(bootstrap([2, 4, 8], [1, 2, 4]), [50., 50.])

    def test_ceiling(self):
        r, p = fixture()
        q = ceiling(r, p, p, "AB")
        self.assertEqual((q["hits"], q["both"], q["shared_errors"]), (7, 3, 1))

    def test_strict_screen(self):
        changes = {"H-"+k: dict(ci=[0.1, 1], folds=[1]*4, omit=[1, 2], net=1) for k in "BPCV"}
        a = dict(changes=changes)
        self.assertTrue(all(all(v.values()) for v in screen(a, a, a).values()))
        changes["H-V"]["net"] = -1
        self.assertFalse(screen(a, a, a)["H-V"]["strict"])

    def test_replay_ties_fail(self):
        a = dict(changes={"S-"+k: dict(net=0, omit=[0, 1]) for k in "BRCV"})
        flags = automatic_gates(a, a, 0)
        self.assertFalse(flags["S-B"]["net"])
        self.assertTrue(flags["S-B"]["paired"])
        self.assertFalse(automatic_gates(a, a, 1)["S-R"]["present"])


if __name__ == "__main__":
    unittest.main()
