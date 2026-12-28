"""Small deterministic fixtures. No GPU or benchmark data needed."""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from mq8_vlm import tag
from mq113_inputs import circle, ellipse, paint
from mq113_capture import rotate
from mq113_decode import decode
from mq113_score import slices


class LimbTests(unittest.TestCase):
    xy = [(30, 40), (90, 40)]
    segments = [((x, y-20), (x, y+20)) for x, y in xy]

    def test_circle_exact(self):
        photo = Image.new("RGB", (120, 80), "grey")
        for xy in (self.xy, [(1.25, 0.75), (117.9, 74.2)]):
            base, _ = circle(photo.size, xy)
            for s in (0, 1):
                np.testing.assert_array_equal(paint(photo, base, s), tag(photo, xy, s))

    def test_orientation_and_budget(self):
        base, r = circle((120, 80), self.xy)
        budget = np.bincount(base.ravel())[1:]
        for turn in (False, True):
            mask, clip = ellipse(base.shape, self.segments, r, budget, turn)
            self.assertFalse(clip)
            np.testing.assert_array_equal(np.bincount(mask.ravel())[1:], budget)
            y, x = np.where((mask == 1) | (mask == 2))
            self.assertEqual(np.ptp(x) > np.ptp(y), turn)
            reverse = [(b, a) for a, b in self.segments]
            np.testing.assert_array_equal(ellipse(base.shape, reverse, r, budget, turn)[0], mask)

    def test_clipped(self):
        s = [[(2, 20), (2, 60)], self.segments[1]]
        mask, clip = ellipse((80, 120), s, 5, [100, 10, 100, 10], False)
        self.assertTrue(clip)
        np.testing.assert_array_equal(np.bincount(mask.ravel())[1:], [100, 10, 100, 10])

    def test_collision_rejected(self):
        with self.assertRaises(ValueError):
            ellipse((80, 120), [self.segments[0]]*2, 5, [1, 1, 1, 1], True)

    def test_rotation(self):
        self.assertEqual([rotate(i) for i in range(4)], ["FEO", "EOF", "OFE", "FEO"])

    def test_color_order(self):
        z = np.zeros((2, 10))
        self.assertEqual(decode(z, 1), (0, False))
        z[0, 9] = z[1, 6] = 3
        for h in (1, -1):
            self.assertEqual(decode(z, h), (h, True))
            self.assertEqual(decode(z[::-1], h), (-h, True))
        with self.assertRaises(ValueError):
            decode(z, 0)
        z[0, 9] = np.nan
        with self.assertRaises(ValueError):
            decode(z, 1)

    def test_no_fallback_in_diagnostics(self):
        data = dict(h=np.array([1, -1, 0]), part=np.array(["leg", "leg", "foot"]))
        for k in ("long", "ambiguous", "multi", "clipE", "clipO"):
            data[k] = np.array([True, False, False])
        groups = dict(slices(data))
        for k in ("long", "ambiguous", "multi", "clipped"):
            self.assertFalse((groups[k] & groups["not_"+k]).any())
            np.testing.assert_array_equal(groups[k] | groups["not_"+k], groups["marked"])


if __name__ == "__main__":
    unittest.main()
