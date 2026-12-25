"""MirrorQA evidence tests. Run python -B -m unittest discover -s tests -p test_mq8.py.

Synthetic arrays exercise order, masking, composition and controlled training only.
"""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mq8_data import pair, population
from mq8_score import decomposition,paired,wilson
from mq8_vlm import requests


class EvidenceTests(unittest.TestCase):
    def test_exclusion_and_unique_sources(self):
        q=[dict(id=k,question='Which hand?',options=['A. Left','B. Right'],image='x') for k in 'abcde']
        s={k:dict(image_sha256=h,source_group=g) for k,h,g in
           [('a','1','p'),('b','1','q'),('c','2','p'),('d','3','r'),('e','4','r')]}
        rows,n=population(q,s,[dict(id='a',sha='1')])
        self.assertEqual(n,5)
        self.assertEqual(len(rows),1)
        self.assertIn(rows[0]['id'],'de')

    def test_anonymous_pose(self):
        p=np.zeros((133,3))
        p[9]=[75,40,.7]
        p[10]=[25,70,.9]
        centers,z=pair(p,100,100)
        self.assertEqual((centers,z),([[25.,70.],[75.,40.]],1))
        p[[9,10]]=p[[10,9]]
        self.assertEqual(pair(p,100,100),(centers,0))
        p[10]=[26,69,.9]
        self.assertEqual(pair(p,100,100),([],None))

    def test_prompt_and_omissions(self):
        rows=[dict(id=str(i),question='Which hand?',options=['A. Left','B. Right']) for i in range(8)]
        specs=list(requests(rows,{'2':[]},2,False))
        self.assertEqual([s[1] for s in specs],[2,2,2,4,6,0])
        self.assertIn('A. Right\nB. Left',specs[1][2])
        self.assertNotIn('Right',specs[2][2])
        ext=list(requests([dict(id='k',object='cup')],{'k':[[2,3],[4,5]]},0,True))
        self.assertEqual([s[0] for s in ext],['act0','idn0','act1','idn1'])
        self.assertNotIn('cup',ext[1][2])

    def test_double_errors(self):
        d=decomposition(np.array([0,1,0,1]),np.array([0,0,1,1]),np.zeros(4,int),np.zeros(4,int))
        self.assertEqual((d['both'],d['double_error'],d['final']),(1,1,2))
        self.assertEqual((d['perfect_action'],d['perfect_id']),(2,2))
        self.assertEqual(paired(np.zeros(8),100)['ci_pp'],[0.,0.])
        self.assertLess(wilson(5,10)[0],.5)

    def test_teaching_control(self):
        import torch
        from mq8_fit import shuffle_by_answer,joint
        left=torch.tensor([0.,1.,1.,0.])
        y=torch.tensor([0.,0.,1.,1.])
        fake=shuffle_by_answer(left,y)
        self.assertEqual(fake.tolist(),[1.,0.,0.,1.])
        a=(fake!=y).float()
        self.assertTrue(torch.equal(joint(a,fake),y))
        self.assertTrue(torch.equal(joint(1-a,1-fake),y))
