"""Synthetic MQ57 tests. Run unittest discover -s tests -p 'test_mq57*.py'."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq57_panel import assign, CELLS
from mq57_score import choose, decisions, compose, identity, conclusion, bootstrap, evaluate
from mq57_capture import requests


def sample(name):
    return [dict(name=name, photo=f"{name}{t}{h}", person=i, target=t, side=t ^ h)
            for i, (t, h) in enumerate(CELLS)]


class Panel(unittest.TestCase):
    def test_no_missing_cell(self):
        self.assertEqual(assign(sample("A")+sample("B")[:3]), list(range(4)))

    def test_global_collision(self):
        rows = sample("A")+sample("B")
        rows[4]["photo"] = rows[0]["photo"]
        with self.assertRaises(ValueError):
            assign(rows)
        rows.append(dict(rows[0], photo="spare"))
        sel = assign(rows)
        self.assertEqual(len({rows[i]["photo"] for i in sel}), 8)
        self.assertEqual(sel[0], 8)

    def test_control_views(self):
        from PIL import Image
        im = Image.new("RGB", (120, 120))
        args = ([4, 4, 100, 100], [[50, 58], [72, 88]], "tennis_racket")
        a = list(requests(im, *args, [8, 10, 55, 24]))
        b = list(requests(im, *args, [14, 19, 33, 45]))
        self.assertEqual([r[1] for r in a], [r[1] for r in b])
        self.assertTrue(all(a[i][0].tobytes() == b[i][0].tobytes() for i in range(6)))
        self.assertNotEqual(a[6][0].tobytes(), b[6][0].tobytes())
        self.assertEqual(a[4][1], a[6][1])
        self.assertNotIn("tennis", a[2][1])
        self.assertIn("tennis racket", a[4][1])


class Predictions(unittest.TestCase):
    def test_bias_cancels(self):
        z = np.zeros((8, 10))
        z[:, 8] = 10
        z[:, 0] = 8
        self.assertEqual(set(decisions(z).values()), {-1})
        z[1, 0] += 1
        z[2, 6] += 1
        z[4, 9] += 1
        z[7, 9] += 1
        self.assertEqual(decisions(z), dict(direct=1, identity=0, action=1, boxed=0))

    def test_missing(self):
        self.assertEqual(choose(1e-12), -1)
        with self.assertRaises(ValueError):
            choose(float("nan"))
        with self.assertRaises(ValueError):
            decisions(np.ones((7, 10)))

    def test_permutation(self):
        a = identity([[51, 4, .9], [50, 70, .8]], [[48, 3], [52, 74]], [100, 100])
        self.assertEqual((a["pose"], a["screen"]), (0, 1))
        b = identity([[50, 70, .8], [51, 4, .9]], [[48, 3], [52, 74]], [100, 100])
        self.assertEqual(b["pose"], 1)

    def test_abstain(self):
        for v, reason in (([10, 0, .49], "confidence"), ([100, 0, .8], "bounds"),
                          ([28, 0, .8], "tie")):
            d = identity([v, [28, 0, .9]], [[10, 0], [28, 0]], [100, 100])
            self.assertEqual((d["status"], d["pose"]), (reason, -1))

    def test_double_error(self):
        t, h = np.array(CELLS).T
        z = np.zeros_like(t)
        p, r = compose(z, z, z, t, h)
        self.assertTrue((p == 0).all())
        self.assertEqual((r["both_wrong"], r["both_right"], r["strict_correct"]), (1, 1, 2))

    def test_shared_fallback(self):
        t, h = np.array(CELLS).T
        p, r = compose(t, np.full_like(h, -1), t ^ h, t, h)
        self.assertEqual([r[k] for k in ("strict_correct", "correct", "fallback")], [0, 4, 4])
        np.testing.assert_array_equal(p, t ^ h)


class Inference(unittest.TestCase):
    def test_cluster(self):
        x = bootstrap([1, -1, -1, 1], np.ones(4, bool), ["a", "a", "b", "b"])
        self.assertEqual(x["ci"], [0., 0.])

    def test_weighted_subset(self):
        x = bootstrap([1, 1, 1, -1], np.array([True, False, True, True]), ["a", "a", "b", "b"])
        self.assertEqual(x["n"], 3)
        self.assertAlmostEqual(x["pp"], 100/3)
        self.assertEqual(x["ci"], [0., 100.])

    def test_gate(self):
        data = [dict(noun=n, action=1-t, boxed=t, direct=t ^ h, nearest=t, pose=h,
                     screen=h, identity=h, target=t, left=h, side=t ^ h)
                for n in range(28) for t, h in CELLS]
        m = evaluate(data)
        self.assertEqual(m["gaps"]["primary"]["pp"], 100.)
        self.assertEqual(conclusion({"q4": m, "q8": m})["priority"], "action")
        m2 = evaluate([dict(r, pose=-1) for r in data])
        self.assertIsNone(conclusion({"q4": m, "q8": m2})["priority"])
        m3 = evaluate([dict(r, action=r["target"], pose=1-r["left"]) for r in data])
        self.assertIsNone(conclusion({"q4": m, "q8": m3})["priority"])
        self.assertEqual(conclusion({"q4": m3, "q8": m3})["priority"], "identity")
