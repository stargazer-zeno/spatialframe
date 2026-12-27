"""Synthetic controls for MQ73. Run unittest discover -s tests -p 'test_mq73*.py'."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq73_blind import MENU, PROMPT
from mq73_capture import template
from mq73_deploy import programs, bind
from mq73_score import subsets, gates
from mq73_verify import pick


def toy():
    text = ["a", "b", "a", "c", "d"]
    tools = np.zeros((5, 2, 7))
    tools[:, 1, 0] = [1, 1, -.01, -1, 1]
    tools[:, 1, 1] = 20.
    return dict(text=np.array(text), part=np.array(["hand", "foot", "hand", "leg", "leg"]),
                tools=tools, h=np.array([1, -1, -1, 1, -1]))


def decide(bank):
    return programs(bank, list("bcda"), np.eye(len(MENU))[[0, 11, 14, 0]])


class Controller(unittest.TestCase):
    def test_prompt_only(self):
        class Spy:
            def apply_chat_template(self, inputs, **kw):
                return inputs, kw
        items, kw = template(Spy(), "Example?")
        self.assertEqual(items, [dict(role="user", content=PROMPT+"Example?")])
        self.assertFalse(kw["enable_thinking"])
        self.assertEqual(len(set(MENU)), 15)

    def test_duplicate_and_part(self):
        d = decide(toy())
        np.testing.assert_array_equal(d["mismatch"], [False, True, False, False, False])
        np.testing.assert_array_equal(d["L"], [1, 0, -1, 1, 0])
        np.testing.assert_array_equal(d["M"], [1, 0, 0, 1, 0])

    def test_domain(self):
        with self.assertRaisesRegex(ValueError, "question domain"):
            programs(toy(), list("abc"), np.eye(15)[:3])

    def test_reject_or_missing(self):
        bank = toy()
        bank["tools"][0, 1, 0] = np.nan
        bank["tools"][3, 1, 1] = 0.
        d = decide(bank)
        base = dict.fromkeys(["R", "P", "M", "D", "F"], -np.ones(5))
        out = bind(bank, d, base)
        np.testing.assert_array_equal(out["L"], [-1, -1, 1, -1, -1])
        np.testing.assert_array_equal(out["M"], base["R"])

    def test_permute_on_live(self):
        bank = toy()
        bank["part"][:] = "leg"
        d = programs(bank, list("abcd"), np.eye(15)[[9, 10, 11, 14]])
        self.assertCountEqual(d["code"], d["shuffled"])
        self.assertEqual(d["S"][-1], 0)
        self.assertTrue(np.any(d["S"] != d["L"]))

    def test_fixed_subset(self):
        bank = toy()
        fixed = dict(code=np.array(["up", "object", "up", "bent", "raised_heel"]),
                     P=np.array([1, 0, 0, 1, -1]))
        m = subsets(bank, decide(bank), fixed)
        np.testing.assert_array_equal(m["rest"], [False, True, True, True, False])
        self.assertEqual(m["uncovered_wording"].sum(), 1)
        self.assertEqual(m["singleton"].sum(), 3)

    def test_guarded_inverse(self):
        values = toy()["tools"][0]
        self.assertEqual(pick("down", values), -1)
        self.assertEqual(pick("straight", values, True), -1)
        self.assertEqual(pick("reject", values), 0)

    def test_two_models_required(self):
        def record():
            return dict(breakdown={p: dict(L=4, R=3, P=4)
                        for p in ("hand", "foot", "leg", "rest", "all")},
                        gaps={k: dict(ci=[.1, 2.]) for k in ("S", "R")})
        models = dict(q4=record(), q8=record())
        self.assertTrue(gates(models)["advance"])
        models["q8"]["gaps"]["S"]["ci"][0] = 0.
        self.assertFalse(gates(models)["advance"])
        models["q8"] = record()
        models["q4"]["breakdown"]["rest"]["L"] = 3
        self.assertFalse(gates(models)["advance"])
