"""Test hidden residual ridge, conservative selection and representation guards.

Usage: unittest discovery. Synthetic matrices verify the dual solution against
an independent primal solve; no model/GPU or evaluation data are needed.
"""
import unittest
import numpy as np
from mirrorframe.hidden_router import residual_fit,residual_scores,choose,unit_hidden,predict

class HiddenRouterTests(unittest.TestCase):
    def test_dual_ridge_matches_independent_primal_solution(self):
        rng=np.random.default_rng(11);x=rng.normal(size=(21,8));y=rng.normal(size=21)
        h=residual_fit(x,y,.1);z=(x-x.mean(0))/np.sqrt(np.mean(np.sum((x-x.mean(0))**2,axis=1)))
        w=np.linalg.solve(z.T@z/21+.1*np.eye(8),z.T@(y-y.mean())/21)
        self.assertTrue(np.allclose(w,h['weight'],atol=1e-12))
        self.assertTrue(np.allclose(residual_scores(h,x),z@w+y.mean(),atol=1e-12))

    def test_selection_rejects_pair_loss_and_accepts_fewer_calls(self):
        anchor=dict(correct=10,pairs=4,calls=8)
        r=dict(correct=10,pairs=3,calls=1,fold_gains=[1,0,0,0,0],penalty=.1,representation='full')
        self.assertIsNone(choose([r],anchor));r['pairs']=4
        self.assertIs(choose([r],anchor),r)
        r['calls']=8;self.assertIsNone(choose([r],anchor))

    def test_hidden_scale_invariance_and_finite_guard(self):
        x=np.arange(2560,dtype=float)
        self.assertTrue(np.allclose(unit_hidden(x),unit_hidden(7*x)))
        with self.assertRaises(ValueError):unit_hidden(np.full(2560,float('nan')))
        with self.assertRaises(ValueError):unit_hidden(np.zeros(32))
        h=dict(base=dict(mean=[0.]*7,std=[1.]*7,weight=[0.]*7,bias=.02),representation='none',threshold=.02)
        self.assertFalse(predict(h,np.zeros(39),x)['call'])

    def test_residual_only_sampled_update_keeps_anchor_frozen(self):
        import tempfile
        from pathlib import Path
        from mirrorframe.hidden_router_run import reinforce
        from mirrorframe.io import sha256
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'hidden.npy';np.save(path,np.ones(2560))
            h=dict(base=dict(mean=[0.]*7,std=[1.]*7,weight=[0.]*7,bias=0.),representation='projection',threshold=0.,
                residual=dict(mean=[0.]*32,scale=1.,weight=[0.]*32,bias=0.))
            feature=dict(features=[0.]*39,hidden_path=str(path),hidden_sha256=sha256(path))
            rows=[dict(question_id='q',selected=a,semantic_answer=s,feature=feature) for a,s in [('D','left'),('T','right')]]
            new,info=reinforce(h,rows,{'q':'right'})
            self.assertEqual(new['base'],h['base'])
            self.assertAlmostEqual(info['gradient_norm'],4.975)
            self.assertAlmostEqual(new['residual']['bias'],.005)
            self.assertEqual(h['residual']['bias'],0.)
