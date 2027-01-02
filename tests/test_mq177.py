"""MQ177 input crossing, single GPU sharing and schedule tests on synthetic data.

python -B -m unittest discover -s tests -p 'test_mq177.py' -v
"""
from collections import Counter
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq177_views as v
from mq177_capture import alone, controls


def dummy(q):
    key = "o" if q["xy"] == [1] else "m"
    texts = {a:q["question"]+a for a in "LRB"}
    stamp = dict(rgb=[key+"0",key+"1"], texts=texts)
    return key, texts, stamp


ROW = dict(original=dict(xy=[1], question="Q"), question="W", translated=[2])


class Cross(unittest.TestCase):
    def test_cross(self):
        with patch.object(v, "inputs", dummy):
            images, texts, stamps = v.render(ROW)
        for cell, s in stamps.items():
            self.assertEqual(s["rgb"][0], cell[1].lower()+"0")
            self.assertEqual(s["texts"]["R"], cell[0]+"R")
        self.assertEqual(images["O"], "o")
        self.assertEqual(texts["W"]["B"], "WB")

    def test_unchanged_question(self):
        with patch.object(v, "inputs", dummy), self.assertRaises(ValueError):
            v.render(dict(ROW, question="Q"))

    def test_unchanged_position(self):
        with patch.object(v, "inputs", dummy), self.assertRaises(ValueError):
            v.render(dict(ROW, translated=[1]))

    def test_counterbalance(self):
        seq = [v.schedule(i) for i in range(198)]
        self.assertEqual(Counter(next(iter(s)) for s in seq),dict(WO=66, QM=66, WM=66))
        for c in v.CELLS[1:]:
            self.assertEqual(Counter(s[c][0] for s in seq),dict(L=66, R=66, B=66))

    def test_actual_calls(self):
        calls = []
        def measure(*args):
            image, prompt = args[-2:]
            calls.append((image,prompt))
            return dict(scores=[[0.]*14]*2, seconds=1, grid=[[1,1,1]]*2, tokens=[3,3])
        with patch.object(v, "inputs", dummy), patch("mq177_capture.measure", measure):
            rec, t = controls(None,None,None,None,ROW,v.render(ROW)[2],5,False)
        self.assertEqual(t, 9)
        self.assertEqual(len(calls), 9)
        self.assertEqual(set(calls), {(c[1].lower(),c[0]+a) for c in v.CELLS[1:] for a in "LRB"})
        self.assertEqual(rec["i"], 5)

    def test_idle(self):
        self.assertEqual(alone([], [(4321, 9540)],9000,9541), 4321)

    def test_shared(self):
        proc = [(1234,9540)]
        self.assertIsNone(alone(proc,proc,9000,9541))
        self.assertIsNone(alone([],proc+[(2,1)],9000,9541))
        self.assertIsNone(alone([],proc,4000,9541))
        self.assertIsNone(alone([],proc,9000,12541))

    def test_no_data(self):
        self.assertIsNone(alone(None,[(1,123)],100,123))
        self.assertIsNone(alone([],None,100,123))
        self.assertIsNone(alone([],[],100,123))
