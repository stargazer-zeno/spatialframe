"""Frame diagnostics. Run python -B -m unittest discover -s tests -p test_mq12_frame.py."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq12_read import cross_view, totals, per_image, side, screen


def example(left, body):
    info = dict(left=left, session="a", seq=0, frame=3, camera=str(left))
    pred = {("key", "photo", t, f):t if f == "image" else body[t]
            for f in ("image","body") for t in (0,1)}
    return per_image(pred, "key", info, "photo")


class FrameTest(unittest.TestCase):
    def test_case_marginal(self):
        self.assertEqual(side([1000, 990, 999.9, 999.9]), 1)
        self.assertEqual(side([-1, 5, 0, 0]), 0)
        self.assertIsNone(side([1, 2, 2, 1]))
        with self.assertRaises(ValueError):
            side([0, float("nan"), 1, 1])

    def test_switch_and_hold(self):
        good = [example(0, [0,1]), example(1, [1,0])]
        self.assertEqual(cross_view(good), dict(pairs=1, image=2, body=2, both=2,
                                               all_eight=1, body_flip=0))
        bad = [good[0], example(1, [0,1])]
        self.assertEqual(cross_view(bad)["body_flip"], 2)
        self.assertEqual(cross_view(bad)["both"], 0)
        self.assertEqual(totals(bad)["four"], 1)
        self.assertEqual(totals(bad)["follows_screen"], 2)

    def test_constant_and_tied(self):
        result = totals([example(0, [1,1]), example(1, [None,None])])
        self.assertEqual(result["body"], dict(singles=1, both=0, constant=1, ties=2))
        self.assertEqual(result["image_only"], 2)

    def test_same_people_across_models(self):
        def model(flags):
            stats = dict(image=dict(both=sum(flags)), body=dict(both=0))
            people = [dict(image=i, body=0) for i in flags]
            return dict(fixed=dict(photo=dict(total=stats, people=people)))
        a = model([1,1,1,1,1,0,0])
        b = model([0,0,1,1,1,1,1])
        self.assertFalse(screen(dict(a=a,b=b))["criterion"])
        self.assertTrue(screen(dict(a=a,b=a))["criterion"])
