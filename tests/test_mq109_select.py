"""Check MQ109 selection, confidence reconstruction, mask keys and post-seal matching."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq89_geometry import dilation
from mq109_read import lookup
from mq109_score import outcomes
from mq109_select import gap2, select, scores, MODES

H = [[0, 0, 20, 20], [180, 0, 200, 20]]


class Select(unittest.TestCase):
    def test_gap(self):
        self.assertEqual(gap2(H[0], H[0]), 0)
        self.assertEqual(gap2(H[0], [30, 30, 50, 50]), 2)
        self.assertEqual(gap2([0, 0, 40, 80], [60, 120, 100, 160]), 2)

    def test_missing(self):
        self.assertEqual(select([], [], H, None)[0], dict.fromkeys(MODES, None))
        self.assertEqual(select(H, [.8, .6], [], None)[0], dict.fromkeys(MODES, 0))
        with self.assertRaisesRegex(ValueError, "inputs"):
            select(H, [.3], [], None)

    def test_confidence(self):
        raw = [dict(box=[-12, 0, 20, 20], label="knife", score=.7),
               dict(box=H[0], label="fork", score=.9),
               dict(box=H[0], label="knife", score=.55)]
        self.assertEqual(scores(dict(raw=raw, boxes=H[:1]), "knife"), [.7])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            scores(dict(raw=raw, boxes=H), "knife")

    def test_mask_key(self):
        self.assertNotEqual(lookup(dict(sha="a", box=H[0])), lookup(dict(sha="a", box=H[1])))
        self.assertNotEqual(lookup(dict(sha="a", box=H[0])), lookup(dict(sha="b", box=H[0])))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "requires OpenCV")
    def test_distance_and_confidence(self):
        k = dilation()
        a, _ = select([[80, 0, 100, 20], H[0]], [.85, .3], H, k)
        self.assertEqual(a, dict(F=0, N=1, O=1, G=1, P=1))
        b, _ = select([[12, 0, 26, 20], H[0]], [.85, .3], H, k)
        self.assertEqual([b["F"], b["G"], b["P"]], [0, 1, 0])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "requires OpenCV")
    def test_tie_keeps_original(self):
        result, _ = select(H, [.5, .5], H, dilation())
        self.assertEqual(set(result.values()), {0})

    def test_joint_veto(self):
        c = dict(regions={"same": H}, boxes=H, selected=dict.fromkeys(MODES, 1))
        record = dict(panels={m: dict(votes=dict.fromkeys("BSVUT", 1)) for m in MODES})
        v = outcomes(c, record, H[0], H, 1)["P"]
        self.assertTrue(v["hand"])
        self.assertFalse(v["object"] or v["both"] or v["strict"] or v["reachable"])
