"""Exercise MQ76 geometry, isolation and matched review budgets.

Run python -B -m unittest discover -s tests -p 'test_mq76*.py' on synthetic cases.
"""
import importlib.util
import itertools
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mq8_data import digest
from mq76_audit import allocate, swap, project
from mq76_geometry import fill, consistency, describe
from mq76_prompts import prompt_path
from mq76_review import aggregate, paired, lowest, crossed, stable, review


class Geometry(unittest.TestCase):
    def test_query_isolation(self):
        with tempfile.TemporaryDirectory() as f:
            p = Path(f) / "rgb_frames/train"
            p.mkdir(parents=True)
            src = p / "im.jpg"
            src.write_bytes(b"synthetic")
            record = dict(file=src.name, sha256=digest(src), boxes=[[1, 3, 50, 60]] * 3)
            self.assertEqual(prompt_path(Path(f), record), src)
            for update in (dict(gold=0), dict(boxes=[[1, 2, 3, 4]] * 4),
                           dict(boxes=[[20, 1, 2, 10]] * 3), dict(file="../test.jpg")):
                with self.assertRaises(ValueError):
                    prompt_path(Path(f), dict(record, **update))
            src.write_bytes(b"different image")
            with self.assertRaises(ValueError):
                prompt_path(Path(f), record)

    def test_rectangle(self):
        a = np.eye(5, dtype=bool)
        a[0, 0] = False
        b = fill(a)
        self.assertEqual(int(b.sum()), 16)
        self.assertTrue((b >= a).all())
        np.testing.assert_equal(fill(b), project(a))
        self.assertFalse(fill(~np.ones_like(a)).any())

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required for distance transforms")
    def test_geometry_and_missing(self):
        masks = np.zeros((3, 270, 480), bool)
        masks[0, 20:25, 10:15] = True
        masks[1, 30:35, 50:55] = True
        masks[2, 20:25, 15:18] = True
        boxes = [[40, 80, 60, 100], [200, 120, 220, 140], [60, 80, 72, 100]]
        self.assertEqual(describe(masks, boxes)[1:], (-1, -1, False))
        self.assertEqual(describe(masks[[1, 0, 2]], [boxes[1], boxes[0], boxes[2]])[1:],
                         (1, 1, False))
        self.assertEqual(consistency(masks, masks, boxes), 0.)
        changed = masks.copy()
        changed[0] = False
        self.assertEqual(describe(changed, boxes)[1:], (-1, 0, True))
        with self.assertRaises(ValueError):
            consistency(masks, changed, boxes)


class Review(unittest.TestCase):
    def test_exact_budget(self):
        s = np.array([0., 1., 1., 1., 2.])
        err = np.array([True, True, False, False, True])
        for k in range(6):
            cases = []
            for p in itertools.permutations(range(len(s))):
                cases.append(err[sorted(p, key=lambda j: s[j])[:k]].sum())
            expected = np.mean(cases)
            self.assertAlmostEqual(lowest(s, err, k, np.zeros(5, bool)), expected)
            self.assertAlmostEqual(allocate(s, k) @ err, expected)
            self.assertAlmostEqual(allocate(s, k).sum(), k)

    def test_stable(self):
        primary = np.array([-1, 0, 1, 1, -1])
        other = [np.array([1, 1, 0, 1, -1]), np.array([-1, 1, 1, -1, -1])]
        flags = stable(primary, other)
        np.testing.assert_array_equal(flags, [0, 0, 0, 0, -1])
        with self.assertRaises(ValueError):
            review(flags, primary, primary, primary == -1, primary, primary)

    def test_missing_first(self):
        err = np.array([False, False, True])
        scores = np.array([0., 1., 3.])
        self.assertEqual(lowest(scores, err, 1, err), 1)
        with self.assertRaises(ValueError):
            lowest(scores, err, 0, err)

    def test_dual_and_drop_frame(self):
        truth = np.array([1, -1, 1, -1])
        a = np.array([1, -1, 1, 1])
        b = np.array([-1, 1, 1, -1])
        frame = np.array([6, 6, 2, 3])
        record = aggregate(a, a, truth, frame)
        self.assertEqual((record["both"], record["single"], record["false_accept"]), (1, 1, 1))
        self.assertEqual(paired(a, b, truth, frame)["leave_one_frame_out"], [-1, 2])
        with self.assertRaises(ValueError):
            aggregate(a, b, truth, frame)

    def test_joint_errors(self):
        a = dict(HH=[0, 0, 1], SH=[0, 1, 0], HS=[0, 0, 0], SS=[1, 1, 0])
        r = crossed({k: np.array(v) for k, v in a.items()})
        self.assertEqual(r["joint_only"], 1)
        self.assertEqual(r["hand_only_persists"], 1)
        self.assertEqual(r["corrected_by_S"], 1)
        self.assertEqual(r["interaction"], 2)

    def test_replacement_can_hurt(self):
        base = np.array([1, -1, 1, -1])
        alt = -base
        truth = np.array([1, 1, -1, -1])
        out = swap(base, alt, truth, np.array([True, False, False, False]))
        self.assertEqual((out["gain"], out["harm"], out["correct"]), (0, 1, 1))
        self.assertEqual(out["uniform_gain"], .5)

    def test_everything_deferred(self):
        y = np.ones(4)
        r = review(np.zeros(4), -y, y, np.zeros(4, bool), y, y)
        self.assertEqual((r["found"], r["missed"], r["advance"]), (4, 0, False))
