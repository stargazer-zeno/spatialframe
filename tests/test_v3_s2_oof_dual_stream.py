"""Offline S2 regression fixtures for shifted prompts, fold isolation and geometry.

Run via unittest discovery. All images, depths, logits and question IDs are synthetic.
"""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))

from v3_s2_build_corpus import disjoint,fault,xview,observed_part
from v3_s2_recount import prediction,vector_choice
from v3_s2_train_and_forward import partition,prompt


class TestS2(unittest.TestCase):
    def test_semantic_letter_equivariance(self):
        for n in (2,3,4):
            opts=['A. cat','B. dog','C. house','D. tree'][:n]
            row=dict(question='Which?',frame='F_ALLO',relation='REL_CLOSER',flags=['clean'],
                     hint='Which dot?',options=opts,margin=.8)
            for p in range(n):
                for s in range(n):
                    out=prompt(dict(row,proposal=p),s)
                    letter=chr(65+(p-s)%n)
                    self.assertIn('proposed_slot='+letter+';',out)
                    self.assertIn(letter+'. '+opts[p][3:],out)
                    self.assertIn('proposed_slot=none;',prompt(dict(row,proposal=None),s))

    def test_fold_membership(self):
        rows=[dict(id='a',parent='a',source_group='g1',fold=0),
              dict(id='b',parent='a',source_group='g1',fold=0),
              dict(id='c',parent='c',source_group='g2',fold=1)]
        self.assertEqual(partition(rows,1),(rows[:2],rows[2:]))
        with self.assertRaises(ValueError):
            partition([*rows[:2],dict(rows[2],source_group='g1')],1)

    def test_cyclic_pool(self):
        for n in (2,3,4):
            for target in range(n):
                raw=[[1800 if (j+s)%n==target else 1500 for j in range(n)] for s in range(n)]
                self.assertEqual(prediction(raw,n),target)
                self.assertEqual(vector_choice(raw),target)
        with self.assertRaises(ValueError):
            prediction([[1,2]],2)
        with self.assertRaises(ValueError):
            prediction([[1,2],[1,float('nan')]],2)

    def test_crops_and_bearings(self):
        row=dict(id='00aa',question='?',options=['left','right'])
        cache=dict(size=[100,60],f_px=90,objects=[dict(box=[30,10,75,45],score=1.,oa={},p=[0,0,2],sigma_p=[.01]*3)])
        for uid in ('00aa','01aa'):
            _,frames,y,boxes=xview(dict(row,id=uid),cache)
            angles=[c['objects'][0]['oa']['mu_oa'] for c in frames]
            self.assertEqual(angles[1]>angles[0],bool(y))
            self.assertEqual(boxes[1][0]<boxes[0][0],bool(y))
            self.assertEqual(boxes[0][2]-boxes[0][0],82)

    def test_anatomical_referent_uses_pose_topology(self):
        self.assertEqual(observed_part(dict(anatomy='left',joints=[91,92,93,94,95]),'human'),'left hand')
        self.assertEqual(observed_part(dict(anatomy='right',joints=[14]),'human'),'right knee')
        self.assertEqual(observed_part(dict(anatomy='left_front',joints=[5,6,7]),'animal'),'left front leg')
        self.assertIsNone(observed_part(dict(anatomy='right',joints=[]),'human'))

    def test_disjoint_intervention(self):
        self.assertFalse(disjoint([0,0,4,4],[3,3,6,6]))
        self.assertTrue(disjoint([0,0,4,4],[4,0,7,4]))
        row=dict(id='a',question='Which hand?',options=['left','right'])
        frames=[dict(legacy={'a':dict(scores=[])})]
        self.assertIsNone(fault(row,frames,'wrong_box'))
        removed=fault(row,frames,'remove')
        self.assertIsNone(removed.geometric_index)
        self.assertEqual(removed.image.size,(512,512))
