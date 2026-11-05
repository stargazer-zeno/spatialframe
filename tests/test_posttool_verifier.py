"""Test public post-observation features and source-pattern matched control.

Usage: unittest discovery. Synthetic logits/answers verify confidence ordering,
agreement behavior and learned choice without model/GPU inputs.
"""
import unittest
import numpy as np
from mirrorframe.posttool_verifier import confidence,features,fit_head,predict,shuffle_targets

class PosttoolTests(unittest.TestCase):
    def test_confidence_uses_actual_candidate_without_gold(self):
        d=dict(side_logits=[2.,0.,-5.],log_normalizer=3.,semantic_answer='left')
        t=dict(side_logits=[0.,3.,-5.],log_normalizer=4.,semantic_answer='right')
        x=features(d,t,'ok','人物身体左侧还是右侧')
        self.assertGreater(x[0],0.);self.assertEqual(x[2:],[1.,1.])
        self.assertEqual(confidence([0.,0.,0.],np.log(6),'invalid')['chosen'],0.)

    def test_agreement_is_not_an_action_or_a_gold_filter(self):
        h=dict(columns=[0],mean=[0.],std=[1.],weight=[10.],bias=10.)
        self.assertEqual(predict(h,[1.,0.,0.,0.],'left','left')['selected'],'D')
        self.assertEqual(predict(h,[1.,0.,0.,0.],'left','right')['selected'],'S')

    def test_ridge_fits_public_disagreements_only(self):
        x=np.zeros((5,4));x[:,0]=[-2.,-1.,1.,2.,1000.];y=np.array([-1,-1,1,1,0]);mask=np.array([1,1,1,1,0],dtype=bool)
        h=fit_head(x,y,mask,[0],.2)
        self.assertAlmostEqual(h['mean'][0],0.);self.assertEqual(h['fit_disagreements'],4)
        self.assertEqual(predict(h,x[0],'left','right')['selected'],'D')
        self.assertEqual(predict(h,x[3],'left','right')['selected'],'S')

    def test_shuffle_preserves_whole_source_and_disagreement_pattern(self):
        y=np.array([1,0,-1,0,0,1,0,-1,1,-1,-1,1]);mask=y!=0
        shuffled,indices=shuffle_targets(y,mask,7)
        self.assertEqual(sorted(shuffled.tolist()),sorted(y.tolist()))
        self.assertTrue(np.array_equal(mask,mask[indices]))
        for i in range(0,len(y),2):self.assertEqual(indices[i+1],indices[i]+1)

    def test_independent_svd_matches_ridge(self):
        import importlib.util
        import sys
        from pathlib import Path
        directory=Path(__file__).resolve().parents[1]/'scripts';sys.path.insert(0,str(directory))
        try:
            spec=importlib.util.spec_from_file_location('posttool_audit_test',directory/'audit_posttool_verifier.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        finally:sys.path.pop(0)
        rng=np.random.default_rng(4);x=rng.normal(size=(30,4));y=rng.choice([-1,0,1],30);mask=rng.random(30)>.4
        for columns in ([0],[0,1,2,3]):
            a=fit_head(x,y,mask,columns,.2);b=module.svd_head(x,y,mask,columns,.2)
            self.assertLess(float(np.max(np.abs(np.r_[a['weight'],a['bias']]-np.r_[b['weight'],b['bias']]))),1e-10)
