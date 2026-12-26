"""Synthetic MQ48 partition checks. Run unittest discover -s tests -p 'test_mq48*.py'."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq41_score import bootstrap
from mq43_score import transition
from mq48_coverage import reconcile, run, split_effect


class Coverage(unittest.TestCase):
    def setUp(self):
        self.y = np.array([1, -1, -1, 1, 1])
        h = np.ones((5, 4), dtype=int)
        self.old = dict(h=np.array([0, 0, 1, -1, 1]), M=h.copy(), H=h.copy())
        self.new = dict(h=np.array([0, -1, 0, -1, -1]), M=h.copy(), H=h.copy())
        self.old["M"][2] = -1
        self.new["M"][1] = -1
        self.new["M"][3] = [1, 1, 0, -1]
        self.new["M"][4] = -1

    def test_all_states_and_mq43(self):
        g = split_effect(self.old, self.new, self.y)
        self.assertEqual([d["n"] for d in g.values()], [1]*5)
        self.assertEqual(g["same"]["mean_delta"], -.5)
        self.assertEqual(g["same"]["all_delta"], -1)
        self.assertEqual(g["reversed"]["all_to_wrong"], 1)
        self.assertEqual(g["acquired"]["wrong_to_all"], 1)
        self.assertEqual(g["lost"]["hurt"], [1]*4)
        e = transition(self.old["M"], self.new["M"], self.y, bootstrap(np.arange(5)))
        reconcile(g, e)
        e["hurt"][0] += 1
        with self.assertRaises(ValueError):
            reconcile(g, e)

    def test_missing_groups_are_zero(self):
        g = split_effect(self.old, self.old, self.y)
        self.assertEqual(g["lost"]["n"], 0)
        self.assertEqual(g["acquired"]["gained"], [0]*4)
        self.assertEqual(sum(v["changed"] for v in g.values()), 0)

    def test_rejects_fallback_change(self):
        self.old["M"][0, 0] = 0
        with self.assertRaises(ValueError):
            split_effect(self.old, self.new, self.y)

    def test_rejects_different_baselines(self):
        self.new["H"][4, 0] = -1
        with self.assertRaises(ValueError):
            split_effect(self.old, self.new, self.y)

    def test_unmatched_score_before_answers(self):
        with patch("mq48_coverage.validate_seal", return_value="lower"), \
             patch("mq48_coverage.load", return_value=dict(kind="hand")), \
             patch("mq48_coverage.labels") as gold:
            with self.assertRaises(ValueError):
                run(None, None, None, None, None, None)
            gold.assert_not_called()

    def test_empty_detector_placeholder(self):
        from types import SimpleNamespace as NS
        import mq33_backends
        torch = NS(isnan=np.isnan, isposinf=np.isposinf, isfinite=np.isfinite,
                   sigmoid=lambda a: 1/(1+np.exp(-a)))
        out = dict(scores=np.empty(0), boxes=np.empty((0, 4)), text_labels=[""])
        proc = NS(post_process_grounded_object_detection=lambda *a, **kw: [out])
        raw = NS(logits=np.array([[[-8., -8.]]]), pred_boxes=np.ones((1, 1, 4)))
        with patch.dict(sys.modules, {"torch": torch}):
            self.assertEqual(mq33_backends.decode(proc, raw, None, (5, 5)), [])
            out["text_labels"] = ["person"]
            with self.assertRaisesRegex(ValueError, "detector length"):
                mq33_backends.decode(proc, raw, None, (5, 5))
            out["text_labels"] = [""]
            raw.logits[0, 0, 0] = 8.
            with self.assertRaisesRegex(ValueError, "missing retained"):
                mq33_backends.decode(proc, raw, None, (5, 5))
