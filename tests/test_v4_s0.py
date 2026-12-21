"""Unit checks for CPU diagnostics. Run unittest discovery with PYTHONPATH=src:scripts."""
import unittest

import numpy as np
import torch
from mirrorframe.spatial_grammar_v3 import SpatialQuerySpec

from v4_s0_replay import scopes, relax, neutral_context, policy, train
from v4_s0_geometry import project, candidate_stats, candidates, unmasked_margin
from v4_s0_verify import auc


class V4Diagnostics(unittest.TestCase):
    def test_scopes(self):
        cases = [dict(frame='F_ALLO',proposal=0,flags=[flag]) for flag in
                 ['multi_instance_ambiguous','missing_entity','clean']]
        cases.extend([dict(cases[0],frame='F_BODY'),dict(cases[0],proposal=None),
                      dict(cases[0],flags=['multi_instance_ambiguous','unsupported_predicate'])])
        s=scopes(cases)
        np.testing.assert_equal(s['E01'],[True,True,False,False,True,True])
        np.testing.assert_equal(s['E02'],[True,False,False,False,False,False])

    def test_padding_and_context(self):
        row=dict(frame='F_BODY',relation='REL_CHIRALITY',proposal=0,flags=['multi_instance_ambiguous'],
                 kind='clean',question='Is the car on the left of the road?',margin=0.,options=['yes','no'])
        raw=np.array([[.9,.1],[.8,.2]])
        d=policy.features(row,raw,np.eye(2),(None,0.,()),4,.65)
        x={k:torch.tensor(np.array([v])).to(torch.float32) if np.asarray(v).dtype==float
           else torch.tensor(np.array([v])) for k,v in d.items()}
        new=neutral_context(x,[row])
        self.assertFalse(torch.equal(x['pre'],new['pre']))
        self.assertEqual(int(new['post2'][0,2:].count_nonzero()),0)
        self.assertTrue(torch.equal(x['mask2'],new['mask2']))
        x['exit'][0]=x['raw'][0]
        net=policy.Policy(x)
        for p in net.parameters():
            p.data.zero_()
        net.route[-1].bias.data[2]=1.
        base=train.pack(policy.predict(net,x,0.))
        y,z=relax(net,x,0.,np.array([True]),base,np.array([[0,2,0,100]]))
        self.assertIn(y[0,0],[0,1])
        self.assertEqual(y[0,3],100)
        self.assertEqual(z[0,0],0)
        self.assertEqual(base[0,3],60)

    def test_axis_and_polarity(self):
        ref=dict(p=[0,0,0],fusion=dict(mu_fuse=0.,sigma_theta=0.))
        obj=dict(p=[1,0,1])
        self.assertEqual(project(ref,obj,'REL_LR'),0)
        self.assertEqual(project(ref,obj,'REL_VIS'),1)
        ref['fusion']['mu_fuse']=np.pi
        self.assertEqual(project(ref,obj,'REL_LR'),1)
        self.assertEqual(project(ref,obj,'REL_VIS'),0)

    def test_no_identity_reuse_or_empty_votes(self):
        spec=SpatialQuerySpec('F_ALLO','REL_LR','subject',('item',))
        objects=[dict(p=[i,0,1],box=[i,0,i+1,1],score=.9,sigma_p=[.1,.1,.1],
                  fusion=dict(mu_fuse=0.,sigma_theta=.1)) for i in range(2)]
        cache=dict(detections={'subject':[0],'item':[0,1]},objects=objects)
        pairs=candidates(spec,cache)
        self.assertEqual(len(pairs),1)
        self.assertGreater(unmasked_margin(spec,cache,pairs),.95)
        vals=candidate_stats([dict(id='a',pairs=[]),dict(id='b',pairs=pairs)],
                             {k:dict(answer_index=0) for k in 'ab'},8)
        self.assertEqual((vals['n'],vals['available'],vals['agree']['n']),(2,1,0))

    def test_weighted_auc(self):
        y=np.array([True,True,False])
        w=np.array([[1,1,1],[1,3,2]])
        np.testing.assert_allclose(auc([1.,2.,1.],y,w),[.75,.875])
