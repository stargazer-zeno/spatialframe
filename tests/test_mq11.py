"""P0 single-window checks. Run unittest discover -s tests -p test_mq11.py."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq11_single import prompts
from mq11_check import signs
from mq11_read import choices, compare, outcome, qualifies


class SingleWindow(unittest.TestCase):
    def test_question_scope(self):
        a = prompts("Which hand is in contact with the soy milk bottle?")
        self.assertEqual(set(a), {"contact", "visible"})
        self.assertTrue(all("the soy milk bottle" in s for s in a.values()))
        self.assertNotIn("hand", a["visible"])
        q = "Which hand is the woman holding up in the picture?"
        self.assertTrue(prompts(q)["action"].startswith(q))
        self.assertNotIn("contact", prompts(q)["action"])

    def test_difference_and_tie(self):
        key = ("q", "contact", "hands")
        jobs = [dict(id="q", kind="contact", condition="hands", side=s) for s in (0, 1)]
        raw = [dict(index=0, yn=[9, 10]), dict(index=1, yn=[3, 1])]
        self.assertEqual(choices(jobs, raw)[key], 1)
        self.assertEqual(choices(jobs[::-1], raw)[key], 0)
        raw[1]["yn"] = [2, 3]
        self.assertIsNone(choices(jobs, raw)[key])
        for malformed in (raw[:1], raw[::-1], [raw[0], dict(index=1, yn=[0, float("nan")])]):
            with self.assertRaises(ValueError):
                choices(jobs, malformed)

    def test_no_forced_assignment(self):
        labels = [dict(id=i, pair="f", target=i) for i in (0, 1)]
        values = {(i, "contact", "hands"):0 for i in (0, 1)}
        stats, hits, pairs = outcome(values, labels, "contact", "hands")
        self.assertEqual((stats["joint"], stats["same"], stats["hit"]), (0, 1, 1))
        self.assertFalse(pairs["f"])
        values[0, "contact", "hands"] = None
        stats, _, _ = outcome(values, labels, "contact", "hands")
        self.assertEqual((stats["ties"], stats["hit"], stats["same"]), (1, 0, 0))
        self.assertEqual(compare(hits, {0:False, 1:True}),
                         dict(n=2, both=0, neither=0, contact_only=1, visible_only=1))

    def test_ranking_does_not_imply_positive_evidence(self):
        result = signs({"a":[(-1, -2), (3, 2)], "b":[(1, -1), (2, -3)], "c":[(1, 0), (-2, 1)]})
        self.assertEqual(result, dict(questions=6, both_no=1, both_yes=1, reverse=1,
                                      zero=1, target_only_yes=2, frames=3, all_target_only_yes=1))

    def test_must_beat_every_control(self):
        d = {m:dict(contact=dict(joint=7), visible=dict(joint=7))
             for m in ("hands", "neighbor", "wrong")}
        self.assertFalse(qualifies(d))
        d["hands"]["contact"]["joint"] = 8
        self.assertTrue(qualifies(d))
        for mode, kind in [("hands", "visible"), ("wrong", "contact"), ("neighbor", "contact")]:
            d[mode][kind]["joint"] = 8
            self.assertFalse(qualifies(d))
            d[mode][kind]["joint"] = 7
