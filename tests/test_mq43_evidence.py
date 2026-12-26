"""Synthetic MQ43 guards. Run unittest discover -s tests -p 'test_mq43*.py'."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq8_data import dump
from mq34_views import fingerprint
from mq39_track import REQUEST
from mq41_score import bootstrap
from mq43_check import fixture
from mq43_views import view, decode, CROPS
from mq43_decide import decisions, observations
from mq43_score import transition, validate_seal, score_one, run


def sample():
    a = [[0, 0, 0] for _ in range(133)]
    a[9] = [55, 62, .8]
    row = (5, dict(sha="x", name="im", size=(100, 80)), a, REQUEST)
    return row, dict(name="im", sha="x", question="Which hand holds a bat?",
                     options=["A. Left", "B. Right"])


def synthetic():
    job, order = fixture(*sample(), True)
    raw = [dict(fingerprint(job[0], q), scores=list(range(10))) for q in job[2]]
    return job, order, raw


class Evidence(unittest.TestCase):
    def test_single_and_dedup(self):
        job, order, raw = synthetic()
        self.assertEqual(len(raw), 4)
        self.assertIsNone(job[3]["original"])
        self.assertEqual(order["recover"], -1)
        self.assertEqual(job[3]["track"], job[3]["recover"])
        result = decode([job], [order], raw)
        self.assertFalse(result["original"][1].any())
        np.testing.assert_array_equal(result["recover"][1], [[2., -2.]])

    def test_reject_unbound(self):
        job, order, raw = synthetic()
        for records in (raw[::-1], raw+raw, raw[:-1], [dict(raw[0], i=0), *raw[1:]]):
            with self.assertRaises(ValueError):
                decode([job], [order], records)
        row, public = sample()
        info = dict(subject_verified=True, fallback="H", choices={k: {} for k in CROPS})
        with self.assertRaises(ValueError):
            view(row, public, dict.fromkeys(CROPS, []), info)

    def test_no_smoke_gold(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            dump(p/"seal.json", dict(kind="lower", mode="smoke"))
            with patch("mq43_score.labels") as gold, self.assertRaises(ValueError):
                run(None, None, None, p, p/"result")
            gold.assert_not_called()

    def test_reject_partial(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            dump(p/"seal.json", dict(kind="hand", mode="full", code={}, files={}))
            with self.assertRaises(ValueError):
                validate_seal(p)
            with self.assertRaises(ValueError):
                observations("hand", "full", [], [], {}, p)

    def test_transition(self):
        old = np.array([[-1]*4, [1]*4, [1]*4, [1, 1, -1, -1]])
        new = np.array([[1]*4, [-1]*4, [1, 1, 1, -1], [1]*4])
        info = transition(old, new, np.ones(4), bootstrap(np.arange(4)))
        self.assertEqual(info["wrong_to_all"], 1)
        self.assertEqual(info["all_to_none"], 1)
        self.assertEqual(info["lost_all_status"], 2)
        self.assertEqual(info["gained"], [1, 1, 2, 2])
        self.assertEqual(info["hurt"], [1, 1, 1, 2])

    def test_threshold_condition(self):
        ids, f = np.arange(4), np.arange(4)
        data = dict(index=ids, H=np.tile([[.2, .1]], (4, 1)))
        params = {f"fold{k}_{name}": np.tile(
            [0., 1., 0.] if name != "BBh" else [1., 1., 0., 0.], (4, 1))
                  for k in f for name in ("M", "SA", "BBh", "fixed")}
        cuts = np.array([[.05]*4, [.2]*4, [.5]*4, [.5]*4])
        h = np.array([1, 1, -1, 0])
        u = np.tile([[.1, -.3]], (4, 1))
        u[-1] = 0
        d = decisions(data, params, cuts, ids, f, (u.copy(), u, h))
        self.assertEqual(d["selected"].sum(1).tolist(), [0, 2, 4, 0])
        self.assertEqual(d["stream"][1].tolist(), [-1]*4)
        self.assertEqual(d["stream"][3].tolist(), [1]*4)
        metrics = score_one({"frame": d}, "frame", np.array([1, -1, 1, -1]), f)
        self.assertEqual(metrics["frame"]["review"]["stream"]["extra"], 1.5)

    def test_model_binding(self):
        from mq43_vlm import run as forward
        with patch.dict(sys.modules, torch=unittest.mock.Mock(), transformers=unittest.mock.Mock()), (
                patch.dict("os.environ", CUDA_VISIBLE_DEVICES="")):
            with self.assertRaises(ValueError):
                forward("full", "q4", None, None, None, None, None, None)
