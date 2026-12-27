"""Synthetic and CPU-only MQ91 input, alignment, cost and gate checks.

python -B -m unittest discover -s tests -p 'test_mq91_internvl.py' -v
"""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq91_views import specifications_for, pictures, tiles, layout, texts
from mq91_decode import decisions, margins, verify
from mq91_stats import interval, contrasts, decision, compare
from mq91_score import limits, merged
from mq84_views import prompts


def stimulus(h=1, part="hand"):
    return dict(i=7, question="Which "+part+" is raised?", part=part, options=["A. Left", "B. Right"],
                wrong="Which "+part+" is lower?", photo=dict(sha="a"*64, size=[120, 120]),
                xy=[[30, 30], [70, 30]] if h else [], dy=45 if h else 0, h=h, donor=2)


def table(v):
    s = specifications_for(v)
    z = np.zeros((len(s), 10))
    z[0, 1] = z[1, 0] = 2
    z[2::2, 8:] = z[3::2, 6:8] = 3
    return dict(i=7, keys=[k[0] for k in s], logits=z.tolist(), tokens=[309]*len(s),
                views=1+2*bool(v["xy"])+2*bool(v["dy"] and v["donor"] is not None),
                tiles=1)


class Inputs(unittest.TestCase):
    def test_mq84_arms(self):
        for h in (1, -1):
            v = stimulus(h)
            for k, j, spec in specifications_for(v):
                if k in ("LQ", "EQ", "NQ"):
                    text = specifications_for(v)[2+spec[3]][2][1]
                    ref = prompts(text, h, v["photo"]["sha"], spec[3])
                    self.assertEqual(spec[1], ref[k[0]])

    def test_side_after_swap(self):
        v = stimulus(-1, "foot")
        jobs = specifications_for(v)
        self.assertIn("Red marks the person's right foot", jobs[4][2][1])
        self.assertIn("Red marks the person's left foot", jobs[5][2][1])
        self.assertEqual(len(jobs), 20)

    def test_wrong_placement(self):
        v = stimulus(part="leg")
        specs = specifications_for(v)
        a = [q[2] for q in specs if q[0] == "LWm"][0]
        self.assertIn(v["wrong"], a[1])
        self.assertNotIn(v["question"], a[1])
        self.assertEqual(a[2], [[30, 75], [70, 75]])

    def test_missing_question(self):
        v = dict(stimulus(), donor=None, wrong=None)
        self.assertEqual(len(specifications_for(v)), 8)
        v = dict(stimulus(), dy=0)
        self.assertEqual(len(specifications_for(v)), 8)

    def test_no_pair(self):
        v = stimulus(0)
        jobs = specifications_for(v)
        self.assertEqual(len(jobs), 2)
        self.assertIn("A. Right", jobs[1][2][1])
        self.assertTrue(all(s[2] is None for _, _, s in jobs))

    def test_pixel_cache(self):
        im = Image.new("RGB", (120, 120))
        specs = specifications_for(stimulus())
        p = pictures(im, specs)
        self.assertIs(p[0], im)
        self.assertEqual(len({x.tobytes() for x in p}), 5)
        specs[2] = ("LQ", 2, specs[2][2])
        with self.assertRaises(ValueError):
            pictures(im, specs)

    def test_row_major_thumbnail(self):
        im = Image.new("RGB", (896, 448), "red")
        im.paste((0, 0, 255), (448, 0, 896, 448))
        t = tiles(im)
        self.assertEqual(len(t), 3)
        self.assertEqual([p.getpixel((200, 200)) for p in t[:2]], [(255, 0, 0), (0, 0, 255)])
        self.assertEqual(t[2].tobytes(), im.resize((448, 448)).tobytes())

    def test_layout(self):
        self.assertEqual(layout([224, 224]), (1, 1))
        self.assertEqual(layout([1080, 1080]), (3, 3))
        self.assertEqual(layout([1200, 900]), (4, 3))

    def test_bad_side(self):
        with self.assertRaises(ValueError):
            texts("Which foot?", "foot", 0, "deadbeef", 0)


class Readout(unittest.TestCase):
    def test_mapping(self):
        for h in (1, -1):
            v = stimulus(h)
            a = decisions(v, table(v))
            self.assertEqual([a["pred"][k] for k in ("LQ", "EWm", "NQ", "D", "fixed")],
                             [h, h, h, 1, -1])

    def test_fallback(self):
        r = stimulus(0)
        z = table(r)
        z["logits"] = [[0]*10]*2
        a = decisions(r, z)
        self.assertEqual(a["pred"], dict(D=0, LQ=0, EQ=0, NQ=0, fixed=0))

    def test_color_bias(self):
        r = stimulus()
        z = table(r)
        z["logits"][3] = z["logits"][2]
        self.assertEqual(decisions(r, z)["pred"]["LQ"], 0)

    def test_unstable_logits(self):
        a = np.full((2, 10), 3000.)
        a[0, 6:8] += 2
        a[1, 8:] += 2
        np.testing.assert_allclose(margins(a, False), [-2., -2.])
        with self.assertRaises(ValueError):
            margins(a*np.inf, False)

    def test_bad_keys(self):
        v = stimulus()
        z = table(v)
        z["keys"][5] = "LQ"
        with self.assertRaises(ValueError):
            decisions(v, z)

    def test_bad_tiles(self):
        v = stimulus()
        z = table(v)
        z["tiles"] = 2
        with self.assertRaises(ValueError):
            decisions(v, z)

    def test_pilot_drift(self):
        z = dict(table(stimulus()), j=0, padded=500, calls=3)
        self.assertEqual(verify([z], [z]), 0.)
        with self.assertRaises(ValueError):
            verify([z], [dict(z, logits=np.array(z["logits"])+.375)])


class Effects(unittest.TestCase):
    def test_merge_chain(self):
        a, b = np.array([0, 0, 1, 1, 3, 4]), np.array([0, 2, 2, 3, 3, 1])
        self.assertEqual(merged(a, b).tolist(), [0, 0, 0, 0, 0, 4])
        self.assertEqual(a[-2], 3)

    def test_interaction(self):
        hit = np.array([[1, 0, 0, 1], [1, 1, 0, 0], [0, 1, 1, 0]], dtype=bool)
        self.assertEqual(contrasts(hit)["interaction"].tolist(), [2, 0, -2])

    def test_cluster_weights(self):
        x = interval([1, 1, 1, -1], ["a", "a", "a", "b"])
        self.assertEqual(x["groups"], 2)
        self.assertEqual(x["pp"], 50.)
        self.assertEqual(x["ci"], [-100., 100.])
        self.assertFalse(x["lower_positive"])

    def test_tied_answer_counts_as_wrong(self):
        r = compare(np.array([0, 1, -1]), np.array([1, 1, 1]), np.array([1, 1, -1]), [0, 1, 2])
        self.assertEqual((r["harm"], r["gain"], r["ties"], r["net"]), (1, 1, 1, 0))

    def test_interval_bound(self):
        r = limits(np.array([[.1, -.4, .8, -.6]]), np.array([1]), [1, -1, -1, 1], .05)
        self.assertEqual((r["low"], r["high"]), (-1, 0))

    def test_go(self):
        p = dict(all=dict(L_D=dict(net=1), E_L=dict(net=0)))
        q = dict(L=dict(interaction=dict(lower_positive=True)))
        self.assertTrue(decision(p, q)["keep_hypothesis"])
        p["all"]["L_D"]["net"] = 0
        self.assertFalse(decision(p, q)["keep_hypothesis"])
        p["all"]["L_D"]["net"] = 5
        q["L"]["interaction"]["lower_positive"] = False
        self.assertFalse(decision(p, q)["keep_hypothesis"])


if __name__ == "__main__":
    unittest.main()
