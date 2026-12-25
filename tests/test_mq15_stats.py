"""Synthetic CPU tests of the MQ15 archive scorer. Use unittest discover."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq15_stats import summarize, _gate


def around():
    # The first pair changes meaning while keeping the same correct letter.
    # The second holds meaning while changing its correct letter.
    y = np.array([0,0,0,3,0,0])
    labels, public = [], []
    for j, answer in enumerate(y):
        opts = ["oak","fir","elm","pine"]
        q = 2 if j < 4 else 3
        if j%2:
            opts = opts[1:] + opts[:1]
        labels.append(dict(gold=int(answer), source="a" if j<4 else "b",
                           pair=72+j//2, turn=("left","right")[j%2]))
        public.append(dict(options=opts, donor=(j+4)%6,
                           question=f"image 1, 2 and 3 as shown in image {q}"))
    z = np.zeros((6,4))
    scores = {k:z.copy() for k in ("text","wrong","full","options","roll",
                                    "template","first","repeat","shuffle","query")}
    # Source a both pairs right, source b follows the change pattern but misses both.
    scores["full"] = np.eye(4)[[0,0,0,3,1,1]]
    scores["roll"] = np.eye(4)[[0,0,0,3,1,2]]
    return scores, labels, public


def video():
    n = 16
    gold = np.arange(n)%4
    labels = [dict(gold=int(g),source=str(j)) for j,g in enumerate(gold)]
    options = ["(1) Left|Above.", "(1) Left.", "(1) Right.", "(1) Left. (2) Right."]
    public = [dict(donor=j^1, options=options) for j in range(n)]
    scores = {k:np.zeros((n,4)) for k in ("text","options","wrong","first","bbox",
                                          "roll","shuffle","repeat","dense","text_no_box")}
    # Independently, each arm misses half. Each indexed target is already aligned.
    a = np.eye(4)[gold] * np.where(np.arange(n)%2 == 0, 3., 1.)[:,None]
    b = np.eye(4)[gold] * np.where(np.arange(n)%2 == 0, 1., 3.)[:,None]
    scores["full"] = a + 1.5*np.eye(4)[(gold+1)%4]
    scores["swap"] = b + 1.5*np.eye(4)[(gold+2)%4]
    return scores, labels, public


class TestScoring(unittest.TestCase):
    def test_turn_and_order(self):
        result = summarize("around",*around(),"dev")
        json.dumps(result,allow_nan=False)
        self.assertIsNone(result["gate"]["method"])
        self.assertEqual((result["n"],result["sources"]), (6,2))
        p = result["pairs"]["full"]
        self.assertEqual((p["all"]["both"],p["all"]["source_acc"]),(2,.5))
        self.assertEqual((p["change"]["changed"],p["change"]["same_letter"]),(2,2))
        self.assertEqual(p["change"]["pattern_only"],1)
        self.assertEqual((p["hold"]["same"],p["hold"]["same_letter"]),(1,0))
        self.assertEqual(result["turn"]["left"]["full"]["correct"],2)
        self.assertEqual(result["query_view"]["3"]["full"]["correct"],0)
        self.assertEqual(result["consistency"]["roll"]["same"],5)

    def test_equal_source_weight_ties_and_empty_stratum(self):
        scores,labels,public = around()
        labels[3]["gold"] = 0
        s = summarize("around",scores,labels,public,"hold")
        self.assertIsNone(s["pairs"]["full"]["hold"]["ci"])
        self.assertEqual(s["arms"]["text"]["unresolved"],6)
        self.assertEqual(s["pairs"]["text"]["all"]["correct_pattern"],0)
        self.assertEqual(s["arms"]["full_roll"]["unresolved"],1)
        d = s["full_vs"]["wrong"]
        self.assertEqual(d["mean"],.375)
        self.assertEqual(d["ci_pp"],[0.,75.])
        self.assertEqual(s["arms"]["full"]["acc"],.5)
        self.assertEqual(s["arms"]["full"]["source_acc"],.375)
        self.assertFalse(s["gate"]["visual"])
        self.assertEqual(s["donor_links"]["components"],1)
        self.assertIsNone(s["donor_links"]["ci"])

    def test_dual_role_comparison(self):
        out = summarize("video",*video(),"dev")
        json.dumps(out, allow_nan=False)
        self.assertTrue(out["gate"]["method"])
        self.assertTrue(out["gate"]["visual"])
        self.assertEqual(out["gate"]["minimum_gain_pp"],50.)
        self.assertEqual(out["consistency"]["swap"]["same"],0)
        self.assertEqual(out["arms"]["full_swap"]["correct"],16)
        self.assertEqual(out["arms"]["full"]["correct"],8)
        self.assertEqual(out["method_vs"]["uniform"]["delta_pp"],75.)
        self.assertEqual(out["method_vs"]["repeat"]["ci"],[1.,1.])
        d = out["method_vs"]["full"]
        self.assertEqual((d["only_a"],d["only_b"],d["both"],d["neither"]),(8,0,8,0))
        self.assertEqual(out["donor_links"]["ci"],[.5,.5])
        self.assertEqual(out, summarize("video",*video(),"dev"))

    def test_option_rules_and_equal_budget_control(self):
        scores,labels,public = video()
        scores["roll"] = scores["swap"]
        result = summarize("video",scores,labels,public,"hold")
        self.assertFalse(result["gate"]["method"])
        self.assertEqual(result["gate"]["strongest"],["full_roll"])
        for name,idx in {"fewest_segments":0,"most_segments":3,"longest":3,
                         "shortest":1,"fixed_C":2}.items():
            arm = result["arms"][name]
            self.assertEqual(arm["correct"],4)
            self.assertEqual(arm["letters"][idx],16)

    def test_gate(self):
        controls = {"text":{"ci":[.01,.1]},"wrong":{"ci":[.02,.2]}}
        comp = {"full":{"mean":.04,"ci":[.01,.1]}}
        self.assertTrue(_gate("video","hold",controls,comp)["method"])
        self.assertFalse(_gate("video","dev",controls,comp)["method"])
        comp["full"]["mean"] = .05
        self.assertTrue(_gate("video","dev",controls,comp)["method"])
        comp["full"]["ci"][0] = 0
        self.assertFalse(_gate("video","hold",controls,comp)["method"])

    def test_reject_invalid_arms_and_pairs(self):
        scores,labels,public = around()
        labels[1]["turn"] = "left"
        with self.assertRaises(ValueError):
            summarize("around",scores,labels,public,"dev")
        scores,labels,public = around()
        public[0]["options"][0] = "spruce"
        with self.assertRaises(ValueError):
            summarize("around",scores,labels,public,"dev")
        scores,labels,public = video()
        scores["full"][0,0] = np.nan
        with self.assertRaises(ValueError):
            summarize("video",scores,labels,public,"dev")
        del scores["full"]
        with self.assertRaises(ValueError):
            summarize("video",scores,labels,public,"dev")
