"""MQ86 rendering, crossed physical decisions, support and cluster gates."""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq77_policy import order
from mq86_check import reconstruct, verify_effects
from mq86_policy import decide
from mq86_score import independent, contrasts, gates, evaluate
from mq86_views import ARMS, SIDE, tiles, boxes, rotation


def play(positive, negative):
    raw = np.zeros((2, 10))
    raw[0, 8:] = positive
    raw[1, 8:] = -negative
    return raw.tolist()


class Layout(unittest.TestCase):
    def setUp(self):
        self.img = Image.new("RGB", (100, 50), "white")
        self.img.paste("green", (0, 0, 50, 50))
        self.points = ((25, 25), (75, 25))

    def test_crop_placement(self):
        jobs, g = tiles(self.img, self.points, (0, 0, 100, 50), "test")
        self.assertFalse(g["overlap"])
        self.assertAlmostEqual(g["padding"], 0)
        self.assertAlmostEqual(g["context"], 2*(.45/1.10)**2)
        self.assertEqual(set(jobs), set(ARMS))
        for k, pair in jobs.items():
            for im, text in pair:
                self.assertEqual(im.size, (2*SIDE, SIDE))
                self.assertEqual(text, "test")
        self.assertEqual(self.img.getpixel((25, 25)), (0, 128, 0))
        a, b = (np.asarray(jobs[k][0][0]) for k in ("C0", "C1"))
        self.assertTrue(np.all(a[SIDE//2, SIDE//2] == (0, 128, 0)))
        self.assertTrue(np.all(b[SIDE//2, SIDE//2] == 255))

    def test_same_hand_moves_without_reflection(self):
        jobs, _ = tiles(self.img, self.points, (0, 0, 100, 50), "test")
        for a in "GC":
            for j in range(2):
                forward = np.asarray(jobs[a+"0"][j][0])
                reverse = np.asarray(jobs[a+"1"][1-j][0])
                np.testing.assert_array_equal(forward, np.roll(reverse, SIDE, axis=1))
        for j in range(2):
            repeated = np.asarray(jobs["D"+str(j)][0][0])
            other = np.asarray(jobs["D"+str(j)][1][0])
            np.testing.assert_array_equal(repeated[:, :SIDE], other[:, SIDE:])

    def test_boundaries(self):
        large, small, g = boxes((100, 50), (10, 10, 90, 40), ((0, 0), (10, 5)))
        self.assertTrue(g["edge"] and g["overlap"] and g["other_wrist"])
        self.assertGreater(g["padding"], 0.)
        self.assertAlmostEqual(large[2]-large[0], 99.)
        self.assertAlmostEqual(small[1][2]-small[1][0], 40.5)

    def test_reject_outside_or_reversed(self):
        for pair in (self.points[::-1], ((1, 0), (100, 0)), ((1, -1), (3, 4))):
            with self.assertRaises(ValueError):
                boxes(self.img.size, (0, 0, *self.img.size), pair)

    def test_position_rotation(self):
        self.assertEqual(set(rotation(j)[0] for j in range(7)), set(ARMS))


class Crossing(unittest.TestCase):
    def test_exhaustive_swaps(self):
        for a, b, c, d in itertools.product((-1, 0, 1), repeat=4):
            r = {k: dict(scores=play(a, b) if k.endswith("0") else play(c, d)) for k in ARMS}
            z = {k: order([v["scores"]]) for k, v in r.items()}
            v = decide(z, np.array([3, 1, -1, 2, 0]), np.array([-1]), np.ones(5))
            target = np.sign([a+b, -c-d])
            np.testing.assert_array_equal(v["C_separate"][0], target)
            np.testing.assert_array_equal(v["G"], [-np.sign(a+b-c-d), 1, -1, 1, 1])
            two, fused, grid = reconstruct(dict(arms=r), "C")
            np.testing.assert_array_equal(two, target)
            self.assertEqual(fused, -v["C"][0])
            np.testing.assert_array_equal(grid, [a, b, -c, -d])
            self.assertNotIn("D", v)

    def test_fusion_cannot_count_as_both(self):
        z = {k: np.array([[4., 4.]]) if k.endswith("0") else np.array([[1., 1.]]) for k in ARMS}
        d = decide(z, np.array([3]), np.array([1]), np.array([1]))
        self.assertEqual(d["C"][0], 1)
        v = independent(d["C_separate"], np.array([1]))
        self.assertTrue(v["slot"][0])
        self.assertFalse(v["both"][0])

    def test_partition(self):
        v = independent(np.array([[1, 1], [-1, -1], [1, -1], [1, 0], [0, 0]]), np.ones(5))
        self.assertEqual([sum(v[k]) for k in ("both", "wrong", "slot", "tie")], [1, 1, 1, 2])

    def test_nan(self):
        z = {k: np.ones((1, 2)) for k in ARMS}
        z["D1"][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            decide(z, np.array([3]), np.array([1]), np.array([1]))

    def test_tolerance(self):
        z = {k: np.full((1, 2), 1e-13) for k in ARMS}
        self.assertEqual(decide(z, np.array([3]), np.array([1]), np.array([-1]))["O"][0], 0)


class Screen(unittest.TestCase):
    def test_cluster_and_random_baseline(self):
        group = np.array(["a", "a", "a", "b", "c"])
        x = np.array([.5, 1, .5, 0, -.5])
        stats = contrasts({"test": (x, np.zeros_like(x))}, group)
        self.assertEqual(stats["test"]["omit_min"], -.5)
        self.assertEqual(verify_effects(group, {"test": x}, stats), 1)

    def test_duplicate_is_not_a_task(self):
        meta = dict(hand=np.array([1, 1, -1]), group=np.array([2, 3, 2]), state=np.full(3, 3))
        z = {k: np.full((3, 2), -1. if k.endswith("1") else 1.) for k in ARMS}
        d = decide(z, meta["state"], meta["hand"], np.ones(3))
        d.update(rows=np.arange(3), h=meta["hand"], **{k: np.ones(3) for k in ("L","M","N","R","direct")})
        for key in ("edge", "overlap", "other_wrist", "padding", "context", "overlap_fraction", "distance"):
            d[key] = np.array([True, False, True])
        result = evaluate(d, meta["hand"], meta)
        self.assertEqual(result["orders"]["pairs"]["C"]["both"], 3)
        self.assertEqual(result["duplicate"]["first"], 3)
        self.assertNotIn("D", result["cells"]["full"]["correct"])

    def test_stopping(self):
        effect = dict(net=2, ci=[1, 10], omit_min=1)
        v = dict(changes=dict(both=effect), C=dict(wrong=1), G=dict(wrong=2))
        d = dict(orders=dict(pairs=v, matched=v, strict=v),
                 changes={"C-"+k: dict(net=1) for k in ("G", "O", "M", "NR")})
        self.assertTrue(all(gates(d, "transfer").values()))
        effect["omit_min"] = 0
        self.assertFalse(gates(d, "transfer")["robust"])
        self.assertTrue(all(gates(d, "mirror").values()))
        d["changes"]["C-NR"]["net"] = -.5
        self.assertFalse(gates(d, "mirror")["full"])


if __name__ == "__main__":
    unittest.main()
