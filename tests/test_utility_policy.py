"""Test utility objectives and sampled score-function updates on synthetic data.

Usage: unittest discovery. Inputs are mock public features/outcomes; outputs
verify selected-action reward, same-start training, and real parameter changes.
"""
import unittest
import numpy as np
from mirrorframe.utility_policy import initial,predict,train,COST
from mirrorframe.utility_policy_run import reinforce

class UtilityPolicyTests(unittest.TestCase):
    def test_expected_utility_improves_opposite_actions(self):
        x=np.zeros((40,39));x[:20,32]=-1.;x[20:,32]=1.;y=np.r_[-np.ones(20),np.ones(20)]
        h=initial(x,np.zeros(40));heads,logs=train(x,y,h,'Utility',25)
        self.assertLess(predict(heads[25],x[0])['probability'],.5)
        self.assertGreater(predict(heads[25],x[-1])['probability'],.5)
        self.assertGreater(logs[0]['gradient_norm'],0.)
        self.assertEqual(heads[0],h)

    def test_sampled_reward_and_gradient(self):
        h=dict(mean=[0.]*7,std=[1.]*7,weight=[0.]*7,bias=0.)
        rows=[dict(question_id='q',selected=a,semantic_answer=s,feature={'features':[0.]*39}) for a,s in [('D','left'),('T','right')]]
        updated,info=reinforce(h,rows,{'q':'right'})
        self.assertAlmostEqual(info['records'][1]['reward'],1-COST)
        self.assertAlmostEqual(info['gradient'][-1],-(1-COST)/2)
        self.assertGreater(updated['bias'],0.)
        self.assertEqual(info['accuracy_disagreement_pairs'],1)

    def test_tied_answers_only_cost_advantage(self):
        h=dict(mean=[0.]*7,std=[1.]*7,weight=[0.]*7,bias=0.)
        rows=[dict(question_id='q',selected=a,semantic_answer='right',feature={'features':[0.]*39}) for a in ('D','T')]
        updated,info=reinforce(h,rows,{'q':'right'})
        self.assertEqual(info['accuracy_disagreement_pairs'],0)
        self.assertLess(updated['bias'],0.)

    def test_independent_analytic_adam_matches_torch(self):
        import importlib.util
        import sys
        from pathlib import Path
        directory=Path(__file__).resolve().parents[1]/'scripts'
        sys.path.insert(0,str(directory))
        try:
            spec=importlib.util.spec_from_file_location('utility_audit_test',directory/'audit_utility_policy.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        finally:sys.path.pop(0)
        rng=np.random.default_rng(18);x=rng.normal(size=(30,39));y=rng.choice([-1.,0.,1.],size=30);h=initial(x,y)
        for arm in ('Utility','Supervised'):
            a,logs=train(x,y,h,arm);b,other=module.numpy_train(x,y,h,arm)
            for step in (25,100,400):
                self.assertLess(float(np.max(np.abs(np.r_[a[step]['weight'],a[step]['bias']]-np.r_[b[step]['weight'],b[step]['bias']]))),1e-10)
            self.assertAlmostEqual(logs[-1]['loss'],other[-1]['loss'],places=10)
