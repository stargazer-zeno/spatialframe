"""Test MQ173 paired reporting with artificial votes, no model or references.

python -B -m unittest discover -s tests -p 'test_mq173_effects.py' -v
"""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq173_geometry import METHODS
from mq173_readout import restore
from mq173_stats import evaluate, interval, pair


class Paired(unittest.TestCase):
    def setUp(self):
        # The new method corrects one direct conflict and leaves one to fallback.
        a=np.ones((3,len(METHODS)),int)
        a[:,METHODS.index("body")]=[-1,0,-1]
        x=dict(fallback=np.array([[1,1,1],[-1,0,1],[-1,-1,-1]]),
               direct=np.ones((3,3),int),tools=a,accepted=np.ones(3,bool),
               people=np.ones(3,int),torso=np.ones(3,bool),category=np.array(["person"]*3),
               part=np.array(["leg"]*3),bins=np.array(["side"]*3),group=np.array([7,7,9]))
        x["answer"]=restore(a,x)
        self.x=x
        self.y=np.array([-1,-1,1])
        self.r=evaluate(x,self.y,np.array([11,12,10]))

    def test_private_fallback(self):
        np.testing.assert_array_equal(self.x["answer"][1,-1],[-1,0,1])
        np.testing.assert_array_equal(self.x["answer"][0,-1],[-1,-1,-1])

    def test_fixed_denominator(self):
        r=self.r["sections"]["all"]["methods"]["body"]
        self.assertEqual(r["empty"],[0,1,0])
        self.assertEqual(r["correct"],[2,1,1])
        self.assertEqual(self.r["correct609"]["body"],[12,12,10])
        self.assertEqual(r["calls"],2)

    def test_tool_separated(self):
        r=self.r["sections"]["all"]["contrasts"]["body_vs_image"]
        self.assertEqual((r["common"],r["joint_gain"],r["joint_loss"]),(2,1,1))
        self.assertEqual(r["net"],[1,0,0])
        self.assertEqual(r["fixed"],[2,1,1])
        self.assertEqual(r["lost"],[1,1,1])

    def test_empty_section(self):
        r=self.r["sections"]["board"]
        self.assertEqual(r["n"],0)
        self.assertEqual(r["methods"]["body"]["correct"],[0,0,0])

    def test_group_interval(self):
        a=np.tile(np.array([True,False])[:,None],(1,3))
        self.assertEqual(interval(a,~a,[1,1]),[[0,0]]*3)
        self.assertEqual(interval(a,~a,[1,2]),[[-100,100]]*3)

    def test_reciprocity(self):
        a=self.x["answer"][:,0]==self.y[:,None]
        b=self.x["answer"][:,-1]==self.y[:,None]
        self.assertEqual(pair(a,b)["fixed"],pair(b,a)["lost"])
