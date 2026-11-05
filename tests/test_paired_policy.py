"""Check pair expectations, source isolation and actual sampled score gradients.

Usage: unittest discovery; synthetic action outcomes avoid model/GPU inputs.
"""
import unittest
import itertools
import numpy as np
from mirrorframe.paired_policy import pair_objective,initial,train,COST
from mirrorframe.paired_policy_run import reinforce

class PairedPolicyTests(unittest.TestCase):
    def test_expected_reward_equals_enumerated_independent_actions(self):
        import torch
        p=np.array([.2,.7]);d=np.array([1.,0.]);t=np.array([0.,1.]);expected=0.
        for actions in itertools.product((0,1),repeat=2):
            a=np.array(actions);c=d+a*(t-d);prob=np.prod(np.where(a,p,1-p))
            expected+=prob*(np.prod(c)+.25*c.sum()-COST*a.sum())
        actual=pair_objective(torch.tensor(p),torch.tensor(d),torch.tensor(t))
        self.assertAlmostEqual(float(actual),expected)

    def test_joint_reward_gradient_and_partner_no_input(self):
        h=dict(mean=[0.]*7,std=[1.]*7,weight=[0.]*7,bias=0.)
        rows=[dict(pair_id='p',question_id=q,selected=a,semantic_answer=s,feature={'features':[0.]*39}) for q,a,s in [('b','D','left'),('b','T','right'),('s','D','right'),('s','D','right')]]
        new,info=reinforce(h,rows,{'b':'right','s':'right'})
        self.assertAlmostEqual(info['records'][0]['reward'],.25)
        self.assertAlmostEqual(info['records'][1]['reward'],1.5-COST)
        self.assertAlmostEqual(info['gradient'][-1],-(1.25-COST)/2)
        self.assertGreater(new['bias'],0.)
        rows[-1]['pair_id']='other'
        with self.assertRaises(ValueError):reinforce(h,rows,{'b':'right','s':'right'})

    def test_pair_training_changes_actual_parameters(self):
        x=np.zeros((20,39));x[::2,32]=1.;x[1::2,32]=-1.
        d=np.tile([0.,1.],10);t=np.ones(20);h=initial(x,np.zeros(20))
        checkpoints,logs=train(x,d,t,h,'Utility',25)
        self.assertGreater(logs[0]['gradient_norm'],0.)
        self.assertGreater(checkpoints[25]['weight'][0],0.)
        self.assertLess(logs[-1]['loss'],logs[0]['loss'])

    def test_independent_numpy_adam_matches_both_objectives(self):
        import importlib.util
        import sys
        from pathlib import Path
        directory=Path(__file__).resolve().parents[1]/'scripts';sys.path.insert(0,str(directory))
        try:
            spec=importlib.util.spec_from_file_location('pair_audit_test',directory/'audit_paired_policy.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        finally:sys.path.pop(0)
        rng=np.random.default_rng(19);x=rng.normal(size=(30,39));d=rng.integers(0,2,30);t=rng.integers(0,2,30);h=initial(x,t-d)
        for arm in ('Utility','Supervised'):
            left,logs=train(x,d,t,h,arm);right,other=module.numpy_train(x,d,t,h,arm)
            for step in (25,100,400):
                self.assertLess(float(np.max(np.abs(np.r_[left[step]['weight'],left[step]['bias']]-np.r_[right[step]['weight'],right[step]['bias']]))),1e-10)
            self.assertAlmostEqual(logs[-1]['loss'],other[-1]['loss'],places=10)
