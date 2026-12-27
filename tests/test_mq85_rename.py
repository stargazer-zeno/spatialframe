"""MQ85 color alignments, cost parity, half-credit intervals and stop gates."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq57_capture import SUFFIX
from mq84_views import prompts
from mq85_policy import combine, deploy
from mq85_views import texts, rotation
from mq85_score import score, stable, screening
from mq85_check import check_effects


class Views(unittest.TestCase):
    def test_swap_only(self):
        base = "Who? "+SUFFIX
        for sha in ("1234", "9876"):
            n = [prompts(base, 1, sha, j)["N"] for j in range(2)]
            z, slot = texts(base, n)
            q, other = texts(base, n[::-1])
            self.assertEqual(z["N"], q["R"])
            self.assertEqual(slot, -other)
            self.assertEqual(z["U"], q["U"])
            self.assertEqual(z["V"], q["V"])
            self.assertNotEqual(z["U"], z["V"])
            self.assertEqual(z["U"][0], z["U"][1])
            self.assertTrue(z["N"][(slot+1)//2].startswith("Who? \nRed marks the person's alpha"))

    def test_reject_duplicate(self):
        n = prompts(SUFFIX, 1, "x", 0)["N"]
        with self.assertRaises(ValueError):
            texts(SUFFIX, [n, n])

    def test_order_parity(self):
        for left, n in ((4, 128), (132, 184)):
            for arm in "NRUV":
                self.assertEqual(sum(rotation(i)[0] == arm for i in range(left, left+n)), n//4)


class Grid(unittest.TestCase):
    def setUp(self):
        self.n = np.array([[4., 6.], [7., 5.]])
        self.r = np.array([[-2., -4.], [-5., -1.]])
        self.alpha = np.array([-1, 1])
        self.d = combine(self.n, self.r, self.n, self.r, self.alpha)

    def test_cross(self):
        np.testing.assert_array_equal(self.d["A"], [0, 0])
        np.testing.assert_array_equal(self.d["B"], [2, 3])
        np.testing.assert_array_equal(self.d["M"], [1, 1.5])

    def test_rename_symmetry(self):
        v = combine(self.r, self.n, self.r, self.n, -self.alpha)
        for k in "MABC":
            np.testing.assert_array_equal(self.d[k], v[k])
        np.testing.assert_array_equal(v["N"], self.d["R"])

    def test_pure_color_bias(self):
        bias = np.array([9., -9.])
        v = combine(self.n+bias, self.r+bias, self.n+bias, self.r+bias, self.alpha)
        for name in self.d:
            np.testing.assert_array_equal(v[name], self.d[name])

    def test_always_alpha(self):
        z = np.repeat(self.alpha[:, None], 2, axis=1)
        d = combine(z, -z, z, z, self.alpha)
        self.assertFalse(d["M"].any())
        self.assertFalse(d["A"].any())
        np.testing.assert_array_equal(d["N"], self.alpha)

    def test_invalid_grid(self):
        for corrupt in (np.zeros((2, 1)), np.full((2, 2), np.inf)):
            with self.assertRaises(ValueError):
                combine(corrupt, self.n, self.r, self.n, self.alpha)

    def test_fallback_and_tie(self):
        state = np.array([-1, 0, 1, 2, 3, 3])
        v = deploy(state, -self.alpha, np.ones(6, int), self.d)
        np.testing.assert_array_equal(v["M"], [-1, 1, 1, 1, 1, -1])
        np.testing.assert_array_equal(v["A"], [-1, 1, 1, 1, 0, 0])
        with self.assertRaises(ValueError):
            deploy(state, np.zeros(2), np.ones(6), self.d)


class Criteria(unittest.TestCase):
    def test_partition(self):
        a = np.array([1, 1, -1, 0, -1])
        b = np.array([1, -1, -1, 1, 1])
        d = stable(a, b, np.ones(5), np.array([0, 1, 0, 1, 1]))
        self.assertEqual(d, dict(both=1, both_wrong=1, flips=2, tied=1, groups=1, n=5))

    def test_half_wins(self):
        n = 16
        y = np.ones(n, int)
        h = y.copy()
        meta = dict(hand=h, state=3*h, group=np.arange(n))
        d = dict(rows=np.arange(n), h=h, alpha=y, grid=np.tile([1, 1, -1, -1], (n, 1)),
                 N=y, R=-y, A=y, B=y, U=-y, V=-y, M=y, C=-y, P=y, L=y, E=y, X=y, direct=y)
        result = score(d, y, meta)
        self.assertEqual(result["grid"]["mixed_or_tied"], n)
        self.assertEqual(result["contrasts"]["M-NR"]["net"], n/2)
        self.assertEqual(result["contrasts"]["AB-NR"]["ci"], [50, 50])
        check_effects(result, y, d, meta["group"])
        self.assertTrue(screening(result)["teacher"])
        self.assertTrue(screening(result)["fixed_text"])
        self.assertFalse(screening(result)["old_gain"])
        result["stability"]["NR"]["groups"] = 9
        self.assertFalse(screening(result)["teacher"])

    def test_consensus_can_be_wrong(self):
        y = np.ones(12, int)
        s = stable(-y, -y, y, np.arange(12))
        self.assertEqual(s["both_wrong"], 12)
        self.assertEqual(s["flips"], 0)


if __name__ == "__main__":
    unittest.main()
