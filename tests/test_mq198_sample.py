"""Synthetic MQ198 roster, rejection, and observation binding checks."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq198_sample import middle, CLIPS, PILOT
from mq198_capture import validate, select


class Inputs(unittest.TestCase):
    def test_sample(self):
        self.assertEqual(len(CLIPS),65)
        self.assertEqual(len(set(CLIPS)),65)
        self.assertFalse(set(CLIPS).intersection(PILOT))
        for h in range(13):
            self.assertEqual([i%30 for i in CLIPS if i//30==h],[9,14,19,24,29])

    def test_middle(self):
        for n in (1,50,51,99,100,134,189,200,201,802):
            self.assertEqual(middle(n)*50,list(range(0,n,50))[len(range(0,n,50))//2])
        with self.assertRaises(ValueError):
            middle(0)

    def test_binding(self):
        item = dict(i=0,sha="a",detections=[],joints=np.zeros((1,133,3)).tolist(),
                    detector_seconds=0.,pose_seconds=1.,evidence_verified=False,**select([]))
        validate(item,0,"a")
        for i,h in ((1,"a"),(0,"b")):
            with self.assertRaises(ValueError):
                validate(item,i,h)
        item["choices"]["largest"][0] = 0
        with self.assertRaises(ValueError):
            validate(item,0,"a")

    def test_largest(self):
        raw = [dict(box=[1,2,10,12],score=.8,label="person"),
               dict(box=[59,90,270,339],score=.6,label="person")]
        z = select(raw)
        self.assertEqual(z["choices"]["first"][0],1)
        self.assertEqual(z["choices"]["largest"][0],2)

    def test_rejection(self):
        z = select([dict(box=[1,2,10,20],score=.25,label="person")])
        self.assertIsNone(z["choices"]["largest"][0])
        self.assertEqual(z["choices"]["frame"][0],0)
