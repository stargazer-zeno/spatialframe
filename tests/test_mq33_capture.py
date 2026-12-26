"""Synthetic checks for MQ33. Run unittest discover -s tests -p 'test_mq33*.py'."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq32_subject import route
from mq33_backends import pose_batch
from mq33_check import Fixtures
from mq33_capture import capture, encode, measure, replay
from mq33_inputs import rows
from mq33_routing import analyze, choose, regions, summary, suppressed

SIZE = (300, 180)
PLAIN = "Which foot is raised?"
HOLD = "Which foot of the person holding the umbrella is raised?"
EDGE = "Which leg of the rightmost athlete is bent?"


def sample(q=PLAIN, i=2):
    cue, noun = route(q)
    return (i, dict(sha="abcd", size=SIZE), dict(question=q, part=q.split()[1]), dict(cue=cue, noun=noun))


def box(x, score=.8, label="person"):
    return dict(box=[x, 4, x+20, 150], label=label, score=score)


def decision(q, labels, objects=(), method="question"):
    req = sample(q)[3]
    raw = {"person": labels}
    if req["noun"]:
        raw[req["noun"]] = objects
    boxes, info = regions(req, raw, SIZE)
    k, why = choose(method, q, req, boxes, info)
    return boxes[k] if k is not None else None, why


class Routing(unittest.TestCase):
    def test_threshold_clip_suppress(self):
        det = [box(-5), box(-4, .85), box(99, .25), box(100, label="people"), box(301)]
        pts, drops = suppressed(det, "person", SIZE)
        self.assertEqual(pts, [(0, 4, 16, 150)])
        self.assertEqual(drops, {"empty": 1, "duplicate": 1, "score_or_label": 2})

    def test_full_phrase(self):
        full = box(20, label="sports ball")
        data, _ = suppressed([box(10, label="ball"), full], "sports_ball", SIZE)
        self.assertEqual(data, [tuple(full["box"])])

    def test_invalid_output(self):
        for bad in [box(float("nan")), box(4, float("inf"))]:
            with self.assertRaises(ValueError):
                suppressed([bad], "person", SIZE)

    def test_no_candidate(self):
        self.assertEqual(decision(PLAIN, []), (None, "no_person"))
        self.assertEqual(decision(PLAIN, [], method="frame"), ((0, 0, *SIZE), "frame"))

    def test_ambiguity(self):
        self.assertEqual(decision(PLAIN, [box(1), box(40)])[1], "multi_person")
        self.assertEqual(decision(PLAIN, [box(1)])[1], "proposal")
        self.assertEqual(decision(EDGE, [box(1)])[1], "no_comparison")
        self.assertEqual(decision("Which leg of the man in red is bent?", [box(1)])[1],
                         "unsupported_attire")

    def test_order(self):
        both = [box(3), box(213)]
        for values in (both, both[::-1]):
            self.assertEqual(decision(EDGE, values)[0][0], 213)
            self.assertEqual(decision(PLAIN, values, method="largest")[1], "tie")

    def test_oversized(self):
        people = [box(i*25) for i in range(9)]
        for method in ("largest", "central", "question"):
            self.assertEqual(decision(EDGE, people, method=method), (None, "person_overflow"))

    def test_unique_object(self):
        people = [box(15), box(215)]
        obj = [box(216, label="umbrella"), box(7, label="umbrella")]
        for method in ("nearest", "overlap", "question"):
            self.assertEqual(decision(HOLD, people, obj, method)[1], "multi_object")
            self.assertEqual(decision(HOLD, people, [], method)[1], "no_object")
            self.assertEqual(decision(HOLD, people, obj[:1], method)[0][0], 215)
        self.assertEqual(decision(PLAIN, people, method="nearest")[1], "no_object_request")

    def test_actor_mixup(self):
        job = sample(HOLD, 1)
        rec = measure(job, Image.new("RGB", SIZE), Fixtures(1))
        rec["boxes"].reverse()
        with self.assertRaisesRegex(ValueError, "box order"):
            analyze(job, rec)

    def test_binding(self):
        job = sample()
        rec = measure(job, Image.new("RGB", SIZE), Fixtures(2))
        for k, v in (("i", 3), ("sha", "other"), ("joints", []), ("det", {})):
            with self.assertRaises(ValueError):
                analyze(job, dict(rec, **{k: v}))

    def test_nonfinite(self):
        job = sample()
        rec = measure(job, Image.new("RGB", SIZE), Fixtures(2))
        rec["joints"][0][0][0] = float("nan")
        with self.assertRaises(ValueError):
            analyze(job, rec)

    def test_missing_joint(self):
        job = sample(PLAIN, 5)
        rec = measure(job, Image.new("RGB", SIZE), Fixtures(5))
        out, d = analyze(job, rec)
        self.assertFalse(out["question"]["middle"])
        self.assertEqual(d["marks"]["question"]["middle"]["reason"], "missing")

    def test_round_trip(self):
        job = sample(HOLD, 1)
        tools = Fixtures(1)
        rec = measure(job, Image.new("RGB", SIZE), tools)
        self.assertEqual(tools.calls, ["person", "umbrella"])
        anon, d = analyze(job, rec)
        self.assertEqual(encode(analyze(job, json.loads(encode(rec)))), encode((anon, d)))
        self.assertEqual(len(anon["question"]["middle"]), 2)
        self.assertNotIn("left_index", encode(anon))
        self.assertFalse(d["subject_verified"])
        self.assertEqual(d["fallback"], "H")
        self.assertEqual(summary([job], [d])["all"]["pose_crops"], 2)

    def test_flip_identity_only(self):
        job = sample(PLAIN, 1)
        rec = measure(job, Image.new("RGB", SIZE), Fixtures(1))
        public, d = analyze(job, rec)
        for pts in rec["joints"]:
            pts[17:23] = pts[20:23] + pts[17:20]
        other, flipped = analyze(job, rec)
        self.assertEqual(public["question"]["middle"], other["question"]["middle"])
        self.assertNotEqual(d["marks"]["question"]["middle"]["left_index"],
                            flipped["marks"]["question"]["middle"]["left_index"])

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            (folder/"seal.json").write_text('{"kind":"integration-only"}')
            with self.assertRaises(ValueError):
                replay(None, None, folder)
            with self.assertRaisesRegex(ValueError, "seal"):
                rows(folder, folder, "full")
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
                with self.assertRaisesRegex(ValueError, "GPU"):
                    capture(None, None, folder, "smoke", folder)

    def test_colors_and_pose_shape(self):
        im = Image.new("RGB", SIZE, (20, 40, 60))
        def tool(arr, bboxes):
            self.assertEqual(arr[0, 0].tolist(), [60, 40, 20])
            return np.zeros((1, 17, 2)), np.zeros((1, 17))
        with self.assertRaises(ValueError):
            pose_batch(tool, im, [(0, 0, *SIZE)])

    def test_replay_integrity_in_memory(self):
        import mq33_capture as c
        from contextlib import ExitStack

        row = sample(HOLD, 1)
        raw = measure(row, Image.new("RGB", SIZE), Fixtures(1))
        anonymous, private = analyze(row, raw)
        values = dict(zip(c.FILES, ([raw], [private], [anonymous], summary([row], [private]),
                                   dict(count=1, mode="smoke", model_forward=True, code={},
                                        upstream=list(c.UPSTREAM), weights=c.WEIGHTS))))
        files = {k: encode(v) for k, v in values.items()}
        test_seal = dict(kind="mq33-tools", files={n: n for n in c.FILES})
        with ExitStack() as stack:
            stack.enter_context(patch.object(c, "rows", return_value=[row]))
            stack.enter_context(patch.object(c, "sources", return_value={}))
            stack.enter_context(patch.object(c, "digest", side_effect=lambda p: p.name))
            stack.enter_context(patch.object(c, "read", side_effect=lambda p: json.loads(files[p.name])))
            stack.enter_context(patch.object(Path, "read_bytes", lambda p:
                                (encode(test_seal) if p.name == "seal.json" else files[p.name]).encode()))
            folder = Path("memory")
            c.replay(None, None, folder)
            for key, changed in [("raw.jsonl", []), ("diagnostics.jsonl", [{}]),
                                 ("anonymous.jsonl", [{}]), ("coverage.json", {})]:
                old = files[key]
                files[key] = encode(changed)
                with self.assertRaises(ValueError):
                    c.replay(None, None, folder)
                files[key] = old
            test_seal["files"]["raw.jsonl"] = "changed"
            with self.assertRaisesRegex(ValueError, "file changed"):
                c.replay(None, None, folder)

    def test_no_assigned_device(self):
        for invalid in ("", "0,1", "-1"):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": invalid}):
                with self.assertRaisesRegex(ValueError, "GPU"):
                    capture(None, None, None, "full", Path("."))

    def test_detector_error_not_empty(self):
        with patch.object(Fixtures, "detect", side_effect=RuntimeError("test failure")):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                measure(sample(), Image.new("RGB", SIZE), Fixtures(0))
