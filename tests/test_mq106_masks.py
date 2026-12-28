"""Run with python -B -m unittest discover -s tests -p 'test_mq106_masks.py'."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq106_capture as capture
import mq106_inputs as inputs
import mq106_read as reader
import mq106_score as score
from mq8_data import digest

CV = importlib.util.find_spec("cv2") is not None


class Masks(unittest.TestCase):
    def test_joint_gate(self):
        p = np.zeros((133, 3))
        p[96:104, :] = p[117:125, :] = [1, 2, .5]
        self.assertEqual(inputs.fingers(p, (2, 3)), [[[1, 2], [1, 2]]]*2)
        for x in ([-1, 2, 1], [1, 2, .499], [1, 3, 1], [2, 2, 1]):
            p[118] = x
            self.assertIsNone(inputs.fingers(p, (2, 3)))

    def test_only_box_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"x"
            inputs.save(out, "visor", [({"sha": "a", "file": "f", "box": [], "y": 1}, {})], {})
            with self.assertRaisesRegex(ValueError, "schema"):
                capture.prompts(out, digest(out/"seal.json"))

    def test_unaligned_bits(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"data"
            p.write_bytes(bytes([128, 32]))
            spec = [dict(grid=(1, 3), area=1)]*2
            self.assertEqual([m.tolist() for m in capture.unpack(p, spec)], [[[1, 0, 0]], [[0, 0, 1]]])
            with self.assertRaisesRegex(ValueError, "extra"):
                capture.unpack(p, spec[:1])
            with self.assertRaisesRegex(ValueError, "count"):
                capture.unpack(p, [dict(grid=(1, 3), area=2)])

    def test_pixel_tie_or_empty(self):
        b = reader.grid_box((3, 1), [1.5, 0, 2.5, 1])
        self.assertEqual(b.tolist(), [[0, 1, 0]])
        for o in (-1, 1):
            self.assertEqual(reader.nearest([[(.5, .5)], [(2.5, .5)]], b, o), o)
            self.assertEqual(reader.nearest([[(1, 1)], [(1, 1)]], b*0, o), o)
        self.assertEqual(reader.nearest([[(0, 1)], [(3, 2), (1.5, .5)]], b, -1), 1)

    def test_overlap_is_not_net(self):
        rows = [dict(gold=[1]) for _ in range(4)]
        pred = {(i, 0): dict(zip("BSH", v)) for i, v in enumerate(
            [(-1, 1, 1), (-1, -1, 1), (1, -1, 1), (-1, 1, -1)])}
        m = score.overlap(rows, pred, [[x] for x in pred])
        self.assertEqual([m[k] for k in ("captured", "other_sam_fix", "lost_by_sam", "human_fix")],
                         [1, 1, 1, 2])
        self.assertIsNone(score.overlap(rows, pred, [[(2, 0)]])["net_fraction"])

    @unittest.skipUnless(CV, "requires OpenCV")
    def test_empty_contact(self):
        m = reader.contact([1, 1, 70, 70], [[0, 0, 55, 22], [120, 120, 159, 200]],
                           np.zeros((270, 480), np.uint8))
        self.assertEqual(list(m["votes"].values()), [-1]*4)

    @unittest.skipUnless(CV, "requires OpenCV")
    def test_hull_holes(self):
        s = np.eye(4, dtype=np.uint8)
        s[0, 3] = 1
        v = reader.regions((4, 4), [0, 0, 4, 4], s)
        self.assertEqual(int(v["V"].sum()), 5)
        self.assertEqual(int(v["R"].sum()), 16)
