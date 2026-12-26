"""MQ39 synthetic controls. Run unittest discover -s tests -p 'test_mq39*.py'."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq39_track import link, unique, retained, analyze, summary, REQUEST
import mq39_capture as runner


def pose(single=False):
    p = [[0, 0, 0] for _ in range(133)]
    for i, x, y in ((0, 50, 10), (5, 65, 25), (6, 35, 25), (9, 72, 40), (10, 22, 45)):
        if i != 10 or not single:
            p[i] = [x, y, .8]
    return p


def row():
    return 2, {"sha": "key", "size": [100, 100]}, pose(True), REQUEST


def rec(*people):
    boxes = [[0, 0, 75, 90], [33, 0, 100, 90]][:len(people)]
    det = [dict(label="person", score=.9-i*.1, box=b) for i, b in enumerate(boxes)]
    return dict(i=2, sha="key", det=dict(person=det), boxes=[[0, 0, 100, 100], *boxes],
                joints=[pose(True), *people])


class Continuity(unittest.TestCase):
    def test_proximal_only(self):
        p = pose()
        p[0][2] = .4
        self.assertEqual(link(p, pose(), (100, 100))["status"], "insufficient")
        p[0][2] = 1
        p[6][0] = 100
        self.assertEqual(link(p, p, (100, 100))["status"], "insufficient")

    def test_far(self):
        p = pose()
        for j in (0, 5, 6):
            p[j][1] += 20
        self.assertEqual(link(p, pose(), (100, 100))["status"], "displaced")

    def test_swap(self):
        p = pose()
        p[5][0], p[6][0] = 49, 51
        q = [v.copy() for v in p]
        q[5], q[6] = q[6], q[5]
        self.assertEqual(link(p, q, (100, 100))["status"], "uncertain")

    def test_competition(self):
        data = [dict(status=v) for v in ("clear", "clear", "uncertain")]
        self.assertEqual(unique(data, 2), (None, "multiple"))
        self.assertEqual(unique(data, 9), (None, "overflow"))

    def test_no_cherry_pick(self):
        public, details = analyze(row(), rec(pose(True), pose()))
        self.assertEqual(public["track"], [])
        self.assertEqual(details["choices"]["track"]["reason"], "multiple")

    def test_retention(self):
        b = pose()
        b[9], b[10] = [66, 40, .9], [73, 40, .9]
        self.assertEqual(retained(pose(True), b, [100, 100]), "side_conflict")
        self.assertEqual(retained(pose(), pose(True), [100, 100]), "missing_or_moved")
        self.assertEqual(retained([[0, 0, 0]]*133, b, [100, 100]), "no_reference")

    def test_transition(self):
        public, details = analyze(row(), rec(pose()))
        self.assertEqual(public["track"], [[22, 45], [72, 40]])
        self.assertFalse(details["subject_verified"])
        self.assertEqual(details["fallback"], "H")
        self.assertEqual(summary([details])["left"]["track/recovery"], 1)
        self.assertEqual(summary([details])["all"]["frame/recovery"], 0)
        details["subject_verified"] = True
        with self.assertRaises(ValueError):
            summary([details])

    def test_tamper(self):
        for k, v in (("i", 4), ("sha", "bad"), ("boxes", []), ("joints", [])):
            with self.assertRaises(ValueError):
                analyze(row(), dict(rec(), **{k: v}))

    def test_multigpu_rejected(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"), self.assertRaises(ValueError):
            runner.capture(None, None, None, None, "smoke", "mock")

    def test_synthetic_replay(self):
        with TemporaryDirectory() as tmp, patch.multiple(
                runner, rows=lambda *a: [row()], verify_models=lambda *a: None,
                versions=lambda: {}, sources=lambda: {}, image=unittest.mock.MagicMock(),
                Instruments=lambda *a: unittest.mock.Mock(device="mock"),
                measure=lambda *a: dict(rec(pose()), detector_seconds=0, pose_seconds=0)), (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="mock")):
            folder = Path(tmp)/"fake"
            runner.capture(None, None, None, folder, "smoke", "mock")
            with (folder/"raw.jsonl").open("a") as f:
                f.write("changed")
            with self.assertRaises(ValueError):
                runner.replay(None, None, None, folder)
