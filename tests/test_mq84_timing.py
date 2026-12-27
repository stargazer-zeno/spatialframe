"""Exercise MQ84 blinding, position signs, shared fallbacks and research gates."""
import copy
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq84_views import SUFFIX, prompts, ARMS, rotation
from mq84_decode import score_rows, decode
from mq84_check import margins, polarity, sensitivity
from mq84_score import panel, decision


class Prompt(unittest.TestCase):
    def test_all_orientations(self):
        base = "Question? "+SUFFIX
        for h in (-1, 1):
            a, b = (prompts(base, h, "file", s) for s in (0, 1))
            self.assertEqual(a["L"], base)
            self.assertEqual(a["E"], b["X"])
            self.assertEqual(a["X"], b["E"])
            self.assertIn("Red marks the person's "+("left" if h > 0 else "right"), a["E"])
            for k in ARMS:
                self.assertTrue(a[k].startswith("Question? "))
                self.assertTrue(a[k].endswith(SUFFIX))

    def test_neutral(self):
        for s in (0, 1):
            a, b = (prompts("Q"+SUFFIX, h, "same", s) for h in (1, -1))
            self.assertEqual(a["N"], b["N"])
            self.assertEqual(a["E"], b["X"])
            self.assertNotEqual(a["N"], prompts("Q"+SUFFIX, 1, "same", 1-s)["N"])
            self.assertNotIn("left", a["N"])
            self.assertNotIn("right", a["N"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            prompts("Bad", 1, "", 0)
        with self.assertRaises(ValueError):
            prompts(SUFFIX, 0, "", 0)

    def test_balance(self):
        for arm in ARMS:
            first = [rotation(i)[0] for i in range(4, 316)]
            self.assertEqual(first[:128].count(arm), 32)
            self.assertEqual(first[128:].count(arm), 46)

    def test_control_cost(self):
        rows = [dict(panel="mirror", i=7)]
        arms = {k: dict(scores=[[0]*10]*2, tokens=[6 if k == "L" else 12]*2,
                        free=30000, seconds=.2) for k in ARMS}
        rec = [dict(index=4, panel="mirror", i=7, arms=arms)]
        _, cost = score_rows(rows, rec, 4)
        self.assertEqual(cost["tokens"]["N"], 24)
        for key, bad in [("N", [12, 13]), ("E", [9, 9]), ("L", [12, 12])]:
            z = copy.deepcopy(rec)
            z[0]["arms"][key]["tokens"] = bad
            with self.assertRaises(ValueError):
                score_rows(rows, z, 4)

    def test_reject_missing(self):
        with self.assertRaises(ValueError):
            score_rows([{}], [], 1)


class Effects(unittest.TestCase):
    def setUp(self):
        self.h = np.array([1, -1, 0, 0, 0])
        self.meta = dict(hand=self.h, state=np.array([3, 3, -1, 0, 2]), group=np.arange(5))
        self.previous = dict(action=np.array([1, 1, 0, 0, 0]), hand=np.array([1, -1, -1, 1, -1]),
                             direct=np.ones(5, int))
        self.z = np.zeros((2, 2, 10))
        self.z[:, 0, 8:] = 5.
        self.z[:, 1, 6:8] = 5.
        self.measured = dict(L=self.z, E=self.z[:, ::-1], N=self.z, X=-self.z)
        self.d, self.drift = decode(self.meta, self.previous, self.measured, self.z)

    def test_routes(self):
        self.assertEqual(self.d["L"].tolist(), [1, -1, -1, 1, -1])
        self.assertEqual(self.d["E"].tolist(), [-1, 1, -1, 1, -1])
        self.assertEqual(self.drift["changed_answers"], 0)

    def test_control_drift(self):
        f = self.measured.copy()
        f["L"] = f["E"]
        d, audit = decode(self.meta, self.previous, f, self.z)
        self.assertEqual(audit["changed_answers"], 2)
        self.assertEqual(d["old"].tolist(), self.previous["hand"].tolist())
        self.assertEqual(d["L"].tolist(), d["E"].tolist())

    def test_channels(self):
        val, per_view = margins(self.z[0])
        self.assertAlmostEqual(val, 5)
        self.assertEqual(per_view, [1, 1])
        biased = self.z[0].copy()
        biased[:, 8:] += 1000
        self.assertAlmostEqual(margins(biased)[0], val)
        self.assertEqual(polarity(-1e-12), 0)

    def test_shared_order(self):
        bad = copy.deepcopy(self.previous)
        bad["action"][1] *= -1
        with self.assertRaises(AssertionError):
            decode(self.meta, bad, self.measured, self.z)

    def test_wrong_consensus(self):
        y = self.previous["hand"]
        result = panel(self.d, y, self.meta)
        self.assertEqual(result["agreement"]["E"]["same_wrong"], 2)
        self.assertEqual(result["contrasts"]["LE"]["gain"], 2)
        self.assertEqual(result["cells"]["fixed"]["correct"]["X"], 3)

    def test_zero_margin(self):
        f = self.measured.copy()
        f["X"] = 0*self.z
        d, _ = decode(self.meta, self.previous, f, self.z)
        result = panel(d, self.previous["hand"], self.meta)
        self.assertEqual(result["agreement"]["X"]["unanswered"], 2)
        self.assertEqual(result["agreement"]["X"]["same_wrong"], 0)

    def test_flips(self):
        h = np.array([1, -1, -1])
        values = {"E": np.array([1., 3., -1.]), "X": np.array([-1., 2., 1.])}
        arms = {k: np.sign(v)*h for k, v in values.items()}
        arms.update(L=-arms["E"], N=arms["E"])
        row = sensitivity(values, h, arms, arms["L"])
        self.assertEqual(row["flips"], 2)
        self.assertEqual(row["all_harm"], 1)

    def test_no_single_panel_rescue(self):
        def positive():
            return dict(contrasts={x: dict(ci=[1, 2]) for x in ("LE", "NE")},
                        action=dict(matched=dict(contrasts=dict(LE=dict(net=1)))))
        sample = {p: {k: positive() for k in ("q4", "q8")} for p in ("transfer", "mirror")}
        self.assertTrue(decision(sample)["advance"])
        for p, k, pair in itertools.product(sample, ("q4", "q8"), ("LE", "NE")):
            d = copy.deepcopy(sample)
            d[p][k]["contrasts"][pair]["ci"][0] = 0
            self.assertFalse(decision(d)["advance"])
        sample["transfer"]["q8"]["action"]["matched"]["contrasts"]["LE"]["net"] = 0
        self.assertFalse(decision(sample)["advance"])


if __name__ == "__main__":
    unittest.main()
