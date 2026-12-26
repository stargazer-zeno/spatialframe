"""Synthetic MQ63 checks. Run unittest discover -s tests -p 'test_mq63*.py'."""
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq63_views import FLAG, render
from mq63_capture import check
from mq63_predict import decode, route, transport, POLICIES
from mq63_score import rank, gate, components
from mq63_verify import rederive, auc


def fake(a=0., b=0., c=0., e=0.):
    z = np.zeros((4, 10))
    z[:, 8:] = np.array([a+b+c+e, -a-b+c+e, -a+b+c-e, a-b+c-e])[:, None]
    return z


class Reflect(unittest.TestCase):
    def test_sensitive(self):
        for q in ("athlete #5", "jersey 18", "the V sign", "far left", "right of", "logo"):
            self.assertIsNotNone(FLAG.search(q))
        self.assertIsNone(FLAG.search("Who hit the ball?"))

    def test_mirror_render(self):
        from PIL import Image
        im = Image.new("RGB", (137, 85))
        pts = [[32.65, 19.5], [127.2, 63.1]]
        d0, d1, r0, r1 = map(np.asarray, render(im, pts, True))
        np.testing.assert_array_equal(r0, d1[:, ::-1])
        np.testing.assert_array_equal(r1, d0[:, ::-1])
        self.assertFalse(np.array_equal(d0, d1))
        self.assertEqual(len(render(im, pts, False)), 2)

    def test_pure_signal(self):
        for odd in (False, True):
            for v in (-2., 0., 3.):
                np.testing.assert_allclose(list(decode(fake(v), odd).values()), v)

    def test_screen_effect(self):
        v = decode(fake(1, 3), False)
        self.assertAlmostEqual(v["F"], 4.)
        self.assertAlmostEqual(v["R"], -2.)
        self.assertAlmostEqual(v["T"], 1.)

    def test_color_effect(self):
        for odd, value in ((False, 5.), (True, -3.)):
            v = decode(fake(1, c=4), odd)
            self.assertAlmostEqual(v["C"], value)
            self.assertAlmostEqual(v["T"], 1.)

    def test_mirror_effect(self):
        for odd in (True, False):
            v = decode(fake(1, e=2), odd)
            self.assertAlmostEqual(v["T"], -1. if odd else 3.)
            self.assertAlmostEqual(v["E"], (v["T"]+v["V"])/2)
            self.assertAlmostEqual(v["E"], (v["F"]+v["R"])/2)

    def test_sensitive_fallback(self):
        np.testing.assert_allclose(list(decode(fake(1, b=2, c=4, e=8)[:2], False).values()), 3.)

    def test_basis(self):
        rng = np.random.default_rng(91)
        for _ in range(10):
            z = rng.normal(size=(4, 10))
            for odd in (True, False):
                v = decode(z, odd)
                np.testing.assert_allclose([v[k] for k in POLICIES], rederive(z, odd)[0])
                shifted = decode(z+rng.normal(size=(4, 1)), odd)
                np.testing.assert_allclose(list(v.values()), list(shifted.values()))

    def test_bad_scores(self):
        with self.assertRaises(ValueError):
            decode(fake()[:3], False)
        with self.assertRaises(ValueError):
            decode(np.full((4, 10), np.nan), False)
        with self.assertRaises(ValueError):
            check(dict(i=0, scores=fake(), stamp=[1, 2], tokens=[5, 5], free=77777), 0, [1, 2])

    def test_route(self):
        b = np.array([1, -1, 1, -1, 1, 1, 1])
        s = np.array([-1, 1, 0, 2, 3, 3, 3])
        h = np.array([0, 0, 0, 0, 1, -1, -1])
        x = np.array([1., 1., 1e-14])
        np.testing.assert_array_equal(route(x, s, h, b), [-1, 1, 1, -1, 1, -1, 0])
        with self.assertRaises(ValueError):
            route(x, s, b, b)

    def test_assignment(self):
        rows = [dict(sha=s, reflect=f) for s, f in (("a", True), ("b", True), ("d", False))]
        data = [fake(1, 3, 4, 2)]*2+[fake(3)[:2]]
        t = dict(state=np.full(3, 3), h=np.array([1, 1, -1]))
        p, a = transport(rows, data, t, np.ones(3))
        np.testing.assert_array_equal(p["T"], [1, -1, -1])
        np.testing.assert_array_equal(p["V"], [-1, 1, -1])
        c = components(a)
        for k, value in zip(("action", "location", "palette", "view"), [1, 3, 4, 2]):
            self.assertAlmostEqual(c[k]["mean"], value)
        with self.assertRaises(ValueError):
            transport(rows, data[::-1], t, np.ones(3))

    def test_tied_rank(self):
        z, t = np.array([1., 2., 2., 4.]), np.array([-1, 1, -1, 1])
        self.assertEqual(rank(z, t)["auc"], .875)
        self.assertEqual(rank(z, t)["auc"], auc(z, t))
        self.assertEqual(rank(z, t)["choose_right"], 4)

    def test_gate(self):
        counts = {s: {k: dict(correct=10 if k == "F" else 11) for k in POLICIES}
                  for s in ("all", "usual", "rare")}
        example = dict(counts=counts, gaps={"all": {"F": dict(ci=[.01, 2])}}, M=dict(mean=11.))
        self.assertTrue(all(gate(example).values()))
        counts["rare"]["T"]["correct"] = 9
        counts["all"]["L"]["correct"] = 10
        example["gaps"]["all"]["F"]["ci"][0] = 0
        example["M"]["mean"] = 11.25
        self.assertEqual(gate(example), dict(interval=False, order=False, colors=False,
                                              mirror=True, historical=False))


if __name__ == "__main__":
    unittest.main()
