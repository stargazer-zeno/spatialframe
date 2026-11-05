"""Check public features, action policy probabilities and real head updates.

Run unittest; synthetic vectors/targets require no model or GPU.
"""
import unittest
import numpy as np
from mirrorframe.decoupled_router import features_from_hidden
from mirrorframe.router_head import optimize,predict


class RouterTests(unittest.TestCase):
    def test_public_features_dimension_and_mass(self):
        h=np.ones(2560);projection=np.zeros((2560,32))
        f=features_from_hidden(h,[0.,0.,0.],np.log(6),'画面左侧还是右侧',projection)
        self.assertEqual(len(f),39);self.assertAlmostEqual(f[35],.5)
        self.assertEqual(f[-2:],[1.,0.]);self.assertAlmostEqual(sum(f[32:35]),1.)

    def test_no_call_on_tie_and_probability(self):
        h=dict(weight=[0.]*39,bias=0.,mean=[0.]*39,std=[1.]*39)
        p=predict(h,[0.]*39);self.assertFalse(p['call']);self.assertEqual(p['probability'],.5)
        h['bias']=.1;self.assertTrue(predict(h,[0.]*39)['call'])
        with self.assertRaises(ValueError):predict(h,[float('nan')]*39)

    def test_opposite_rewards_learn_opposite_routes(self):
        x=np.zeros((4,39));x[:,0]=[-1.,-1.,1.,1.];y=np.array([-1.,-1.,1.,1.])
        w,b,steps=optimize(x,y,100)
        self.assertGreater(w[0],0.);self.assertGreater(steps[0]['gradient_norm'],0.)
        self.assertLess(steps[-1]['loss'],steps[0]['loss'])

    def test_independent_optimizer_reproduces_weights(self):
        import importlib.util
        from pathlib import Path
        path=Path(__file__).resolve().parents[1]/'scripts/audit_decoupled_router.py'
        spec=importlib.util.spec_from_file_location('router_audit_test',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        rng=np.random.default_rng(7);x=rng.normal(size=(20,39));y=rng.choice([-1.,0.,1.],size=20)
        w,b,_=optimize(x,y,400);independent=module.numpy_adam(x,y)
        self.assertLess(float(np.max(np.abs(np.r_[w,b]-independent))),1e-8)
