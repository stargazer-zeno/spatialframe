"""Test MQ131 side semantics, accounting, panel isolation and matched controls.

Run python -B -m unittest discover -s tests -p 'test_mq131*.py' -v.
No images, weights, training scores or labels required.
"""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq131_replay import margins, composite, costs
from mq131_audit import word
from mq131_bias import control
from mq131_score import accuracy, bias, change, main


class WordTests(unittest.TestCase):
    def test_swap_sign_and_pooling(self):
        z = np.zeros((3, 1, 6))
        z[0, 0, :2] = [1, 5]
        z[1, 0, :2] = [7, 9]
        z[2, 0] = [200, -300, 4, -3, 3.9, 3.9]
        v = margins(z)
        self.assertEqual([v[k][0] for k in ("N", "S", "E")], [4, -2, 1])
        self.assertGreater(v["W"][0], 0)
        self.assertAlmostEqual(v["W"][0], word(z[2, 0, 2:]))

    def test_translation_and_case(self):
        z = np.arange(36).reshape(3, 2, 6)
        w = margins(z)["W"]
        z = z[:, :, [0, 1, 3, 2, 5, 4]] + 10000
        np.testing.assert_allclose(w, margins(z)["W"])

    def test_word_ignores_option_logits(self):
        z = np.zeros((3, 2, 6))
        z[2, :, :2] = [1e6, -1e6]
        np.testing.assert_array_equal(margins(z)["W"], np.zeros(2))

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            margins(np.full((3, 1, 6), np.inf))

    def test_order_repeat_ignores_ties(self):
        a = np.array([[-1], [1], [1], [0], [0]])
        b = np.array([[1], [-1], [1], [1], [0]])
        self.assertEqual(bias(a, b), dict(AA=[1], BB=[1], same_side=[1], any_tie=[2]))

    def test_charge_high_vs_low(self):
        f = np.array([[[1, 2, 3, 4, 5]]])
        self.assertEqual([costs(f, k).item() for k in ("W", "E", "HN", "HS", "H")], [3, 3, 4, 5, 9])

    def test_replacement_and_new_request(self):
        d = dict(base_tokens=np.array([[80], [0], [50]]), base_count=np.array([2, 0, 2]),
                 fees=np.full((3, 1, 5), 22), M=np.ones((3, 1)), W=-np.ones((3, 1)))
        pred, fee, n = composite(d, np.array([True, True, False]), "W")
        self.assertEqual(n.tolist(), [1, 1, 2])
        self.assertEqual(fee[:, 0].tolist(), [22, 22, 50])
        self.assertEqual(pred[:, 0].tolist(), [-1, -1, 1])

    def test_side_recalls_include_abstentions(self):
        y = np.array([-1, -1, 1])
        p = np.array([[-1], [0], [-1]])
        a = accuracy(p, y)
        self.assertEqual(a["balanced"], [25.])
        self.assertEqual(a["unanswered"], [1])
        self.assertIsNone(accuracy(p[:2], y[:2])["balanced"])

    def test_change_direction(self):
        y = np.array([1, -1, -1])
        v = dict(W=y[:, None], E=np.ones((3, 1)))
        self.assertEqual(change(v, y, "W-E")["net"], [2])

    def test_frequency_matched_control(self):
        y = np.array([-1, 1, -1, -1])
        r = control(y, y, np.repeat(["hand", "foot"], 2))
        self.assertEqual(r["mean"], 3)
        self.assertEqual(r["tail_ge"], .5)
        self.assertEqual(r["assignments"], "2")

    def test_reject_tie_in_binary_permutation(self):
        with self.assertRaises(ValueError):
            control(np.array([0]), np.array([1]), np.array(["foot"]))

    def test_no_gold_before_audit(self):
        with patch("mq131_score.frozen", side_effect=ValueError), patch("mq131_score.answers") as read:
            with self.assertRaises(ValueError):
                main(*([None]*4))
            read.assert_not_called()
