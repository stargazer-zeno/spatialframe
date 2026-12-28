"""Unit and invariant checks for the protected HICO evidence experiment."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq111_capture import views, rotate
from mq111_decode import rules, margin
from mq111_geometry import protect, intervene, translate
from mq111_score import effect, compare


@unittest.skipUnless(importlib.util.find_spec("cv2"), "needs template matching")
class Matching(unittest.TestCase):
    def test_translation_exhaustive(self):
        points = [(2, 3), (9, 4)]
        m = np.zeros((7, 12), bool)
        m[2:4, 2] = m[3, 3] = True
        avoid = m.copy()
        avoid[:, :2] = True
        avoid[3, 6] = True
        c, info = translate(m, avoid, points)
        y, x = np.nonzero(m)
        def distances(a, b):
            return [math.dist((x.mean()+a, y.mean()+b), p) for p in points]
        expected = []
        for dy in range(-2, 4):
            for dx in range(-2, 9):
                if avoid[y+dy, x+dx].any():
                    continue
                left, right = distances(dx, dy)
                if left <= right:
                    score = sum((u-v)**2 for u, v in zip(distances(0, 0), (left, right)))
                    expected.append((score, dx*dx+dy*dy, dy, dx))
        self.assertEqual(len(expected), info["matches"])
        self.assertEqual(min(expected)[2:], (info["dy"], info["dx"]))
        self.assertEqual(int(c.sum()), 3)
        self.assertFalse((c & avoid).any())

    def test_no_wrap_no_side_switch(self):
        mask = np.zeros((3, 12), bool)
        mask[:, 0:3] = True
        blocked = mask.copy()
        blocked[:, 3:7] = True
        self.assertIsNone(translate(mask, blocked, [(1, 1), (10, 1)]))

    def test_failure_types(self):
        full = np.ones((4, 8), bool)
        blank = ~full
        def status(protected, enough):
            r, pair = intervene(full, full, blank, protected, [(1, 2), (6, 2)], enough)
            self.assertIsNone(pair)
            return r["status"]
        self.assertEqual(status(blank, False), "hands")
        self.assertEqual(status(full, True), "empty")
        self.assertEqual(status(blank, True), "layout")


class Probe(unittest.TestCase):
    def test_protect_includes_marks(self):
        h, p = protect([100, 50], [1, 2, 97, 47], [[10, 10], [70, 20]], [[23, 3, 38, 8]])
        self.assertTrue(p[2, 38] and h[7, 33] and p[20, 70] and p[10, 15])
        self.assertFalse((h & ~p).any())

    def test_control_preserves_text_and_ring(self):
        a = np.zeros((3, 4, 3), np.uint8)
        b = a.copy()
        b[1, 3] = 255
        src = [(Image.fromarray(a), "one"), (Image.fromarray(b), "two")]
        masks = np.zeros((2, 3, 4), bool)
        masks[0, 2, 1] = masks[1, 0, 2] = True
        self.assertEqual(rotate(4), "TCB")
        trial = views(src, masks)
        self.assertEqual(trial["T"][0][0].getpixel((1, 2)), (128,)*3)
        self.assertEqual(trial["C"][1][1], "two")
        self.assertEqual(trial["C"][1][0].getpixel((3, 1)), (255,)*3)
        masks[1, 1, 3] = True
        with self.assertRaisesRegex(ValueError, "ring"):
            views(src, masks)

    def test_color_and_anatomy(self):
        x = np.zeros((2, 10))
        x[0, 8:] = 3.
        x[1, 6:8] = 5.
        self.assertAlmostEqual(margin(x, -1), -4.)
        self.assertAlmostEqual(margin(x[::-1], 1), -4.)
        self.assertAlmostEqual(margin(x[::-1], -1), 4.)

    def test_contrast_and_zero(self):
        self.assertEqual(rules(1, 3, 1)["contrast"], -1)
        self.assertEqual(rules(1, 3, 1)["reverse"], 1)
        self.assertEqual(rules(-1, 2, 3)["contrast"], -1)
        self.assertEqual(rules(-1, 2, 2)["diff"], -1)

    def test_counts_and_groups(self):
        stats = effect([1, 2, -2], ["a", "a", "b"])
        self.assertAlmostEqual(stats["macro"], -.25)
        self.assertEqual(stats["min_delete"], -2)
        self.assertEqual(effect([], []), {"n": 0})
        z = np.array([1, 1, -1])
        hit = np.array([False, True, True])
        s = compare(z, -z, z, ["a", "a", "b"], hit)
        self.assertEqual(s["side"]["net"], 3)
        self.assertEqual(s["joint"]["net"], 2)


if __name__ == "__main__":
    unittest.main()
