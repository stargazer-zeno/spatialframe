"""Synthetic marker and held-out geometry tests. Run unittest discover -s tests -p test_mq31*.py."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq31_audit import interval, examine
from mq31_chains import (extract, select, locate, prompt, views, separate,
                         side_margin, order)


SIZE = (120, 100)
PAIR = ((20., 20.), (80., 20.))


def scene():
    return dict(hip=PAIR, knee=PAIR, ankle=((20., 80.), (80., 80.)),
                heel=((20., 76.), (80., 76.)), toe=((30., 90.), (90., 90.)))


class TestMarker(unittest.TestCase):
    def test_layout(self):
        a, b = [[0, 0, 0]]*133, [[0, 0, 0]]*136
        for i, j in enumerate([20, 22, 24, 21, 23, 25]):
            a[17+i] = [10+i, 20, .5]
            b[j] = [10+i, 20, 2]
        x = extract(a, SIZE, "coco133")
        self.assertEqual(x, extract(b, SIZE, "halpe136"))
        self.assertEqual(x["toe"], ((10.5, 20.), (13.5, 20.)))
        self.assertEqual(x["heel"], ((12., 20.), (15., 20.)))

    def test_visibility(self):
        b = [[0, 0, 0]]*136
        b[20], b[22], b[25] = [12, 1, 1], [7, 9, 2], [120, 0, 2]
        x = extract(b, SIZE, "halpe136")
        self.assertEqual(x["toe"], ((7, 9), None))
        self.assertEqual(x["heel"], (None, None))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            extract([], SIZE, "coco133")
        with self.assertRaises(ValueError):
            extract([[float("nan"), 2, .6]]*133, SIZE, "coco133")

    def test_subject(self):
        for data, resolved in (([], True), ([scene()]*2, True), ([scene()], False)):
            self.assertFalse(locate(data, SIZE, "foot", "middle", resolved=resolved)[0])

    def test_fallback(self):
        s = scene()
        s["toe"] = ((15., 10.), None)
        self.assertIsNone(select(s, SIZE, "foot", "margin"))
        self.assertTrue(select(s, SIZE, "foot", "ankle"))
        self.assertEqual(list(views(None, "", "foot", ())), [])

    def test_spacing(self):
        self.assertFalse(separate(((5, 5), (5, 99)), SIZE))
        self.assertFalse(separate(((5, 5), (12, 5)), SIZE))
        self.assertTrue(separate(((5, 5), (13, 5)), SIZE))

    def test_margin(self):
        self.assertAlmostEqual(side_margin(PAIR, PAIR), 30.)
        self.assertAlmostEqual(side_margin(PAIR, PAIR[::-1]), -30.)
        self.assertAlmostEqual(side_margin(PAIR, ((50., 5.), (80., 4.))), 0.)
        self.assertEqual(order(PAIR, PAIR[::-1]), "reverse")

    def test_tie_prefers_middle(self):
        p, t, m = select(scene(), SIZE, "leg", "margin")
        self.assertEqual((p, t, m), (((20., 50.), (80., 50.)), .5, 30.))

    def test_side_permutation(self):
        z = scene()
        z["knee"] = ((90., 1.), (20., 38.))
        for part in ("leg", "foot"):
            a, i = locate([z], SIZE, part, "margin", resolved=True)
            b, j = locate([{k: p[::-1] for k, p in z.items()}], SIZE, part, "margin", resolved=True)
            self.assertTrue(a)
            self.assertEqual(a, b)
            self.assertEqual(i["left_index"], 1-j["left_index"])
            self.assertEqual(i["fraction"], j["fraction"])

    def test_coincident_centers(self):
        z = scene()
        z["ankle"] = z["ankle"][::-1]
        self.assertIsNone(select(z, SIZE, "leg", "middle"))
        result = select(z, SIZE, "leg", "margin")
        self.assertLess(result[2], 0)

    def test_disjoint_held_out(self):
        for part, hidden in (("foot", "ankle"), ("leg", "hip")):
            z = scene()
            for method in ("middle", "margin"):
                r = select(z, SIZE, part, method)
                self.assertEqual(r, select(dict(z, **{hidden: (None, None)}), SIZE, part, method))

    def test_wrong_side(self):
        z = scene()
        z["hip"] = PAIR[::-1]
        self.assertEqual(examine(z, SIZE, "leg", Counter()), (False, False, "same"))

    def test_prompt(self):
        q = prompt("Which foot is lifted?", "foot")
        self.assertNotIn("hand", q)
        with self.assertRaises(ValueError):
            prompt("Which leg is lifted?", "foot")
        with self.assertRaises(ValueError):
            prompt("Which foot?\nA. Left", "foot")

    def test_render(self):
        from PIL import Image
        im = Image.new("RGB", SIZE, "white")
        a, b = views(im, "Which leg is straight?", "leg", PAIR)
        self.assertEqual(a[1], b[1])
        self.assertEqual(a[0].getpixel((20, 15)), b[0].getpixel((80, 15)))
        self.assertNotEqual(a[0].getpixel((20, 15)), b[0].getpixel((20, 15)))
        self.assertEqual(im.getpixel((20, 15)), (255, 255, 255))
        with self.assertRaises(ValueError):
            list(views(im, "Which leg?", "leg", PAIR[::-1]))

    def test_bootstrap(self):
        z = interval({"a": [1, 1], "b": [-1]})
        self.assertAlmostEqual(z["equal_photo"], 0)
        self.assertEqual(z["ci95"], [-1., 1.])
        self.assertEqual(interval({"x": [0, 1]})["ci95"], [.5, .5])
