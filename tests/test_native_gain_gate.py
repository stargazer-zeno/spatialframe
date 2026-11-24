"""Run focused CPU checks of the native gain policy using synthetic choices only."""

import copy
import json
import unittest

import numpy as np
from mirrorframe import native_gain_gate as p


def constant_rule(dim, intercept):
    return p.Rule((0.0,) * dim, (1.0,) * dim, (0.0,) * dim, intercept)


def policy(pre, post):
    return p.Policy(constant_rule(4, pre), constant_rule(10, post), {})


class Gain(unittest.TestCase):
    def test_rotation_softmax_before_averaging_and_shift_sign(self):
        raw = np.array([[1, 3, 0, -4], [2, 0, 1, -1], [-2, 1, 0, 5], [4, -1, -2, 0]], float)
        expected = []
        for s,r in enumerate(raw):
            denominator = sum(np.exp(r))
            expected.append([np.exp(r[(j-s)%4])/denominator for j in range(4)])
        view = p.rotations(raw)
        np.testing.assert_allclose(view.probs, np.mean(expected,axis=0))
        shuffled = p.rotations(raw[[2,3,0,1]], [2,3,0,1])
        np.testing.assert_allclose(view.features, shuffled.features)
        self.assertEqual(view.pred, shuffled.pred)
        for bad in ([[1,2,3]], [[1,2,3,4],[2,3,4,1]], [[float("nan"),1]]):
            with self.assertRaises(ValueError):p.rotations(bad)

    def test_permutation_invariance_and_tie(self):
        d = np.array([[.07,.2,.43,.3],[.1,.15,.55,.2],[.2,.05,.45,.3],[.3,.1,.4,.2]])
        m = d[:,[0,1,3,2]]
        a,b = map(p.aligned_probabilities,(d,m))
        perm = [1,3,0,2]
        aa,bb=map(p.aligned_probabilities,(d[:,perm],m[:,perm]))
        np.testing.assert_allclose(a.features, aa.features)
        np.testing.assert_allclose(p._post_features(a,b),p._post_features(aa,bb))
        dec = p.predict_one(policy(1,1),a,lambda:b)
        dec2 = p.predict_one(policy(1,1),aa,lambda:bb)
        self.assertEqual(perm[dec2.pred],dec.pred)
        tie = p.aligned_probabilities([.5,.5])
        with self.assertRaises(ValueError):p.predict_one(policy(1,1),tie,lambda:None)
        for texts in (["z","a"],["a","z"]):
            r=p.public_raw_choice(tie,texts)
            a=p.predict_one(policy(1,1),tie,lambda:self.fail("read marked for tied raw"),r)
            self.assertEqual(texts[a.pred],"a")
            self.assertFalse(a.request)

    def test_callback_precedes_observation_and_fallback(self):
        a=p.aligned_probabilities([.7,.3]); b=p.aligned_probabilities([.15,.85])
        f=lambda:self.fail("unrequested marked accessed")
        for pre in (-1,0):
            d=p.predict_one(policy(pre,1),a,f)
            self.assertFalse(d.request);self.assertEqual(d.pred,0)
        seen=[]
        d=p.predict_one(policy(1,1),a,lambda:seen.append(True))
        self.assertTrue(d.request);self.assertFalse(d.available);self.assertEqual(d.pred,a.pred);self.assertEqual(len(seen),1)
        for marked in (a,p.aligned_probabilities([.5,.5])):
            d=p.predict_one(policy(1,1),a,lambda:marked)
            self.assertTrue(d.available); self.assertFalse(d.accepted);self.assertEqual(d.pred,0)
        self.assertEqual(p.predict_one(policy(1,0),a,lambda:b).pred,0)
        self.assertEqual(p.predict_one(policy(1,1),a,lambda:b).pred,1)

    def test_nested_training_and_nondecisive_rows(self):
        groups=[f"source-{i//2}" for i in range(200)]
        rng=np.random.default_rng(1234)
        d=[];m=[];labels=[]
        for i in range(len(groups)):
            is_low = i%2==0
            d.append(p.aligned_probabilities([.51,.49] if is_low else [.93,.07]))
            m.append(p.aligned_probabilities([.05,.95] if is_low else [.46,.54]))
            labels.append(int(rng.random() < (.84 if is_low else .13)))
        helds=[]
        for train,held in p.group_folds(groups):
            self.assertTrue(set(groups[i] for i in train).isdisjoint(groups[i] for i in held))
            helds.extend(held)
        self.assertEqual(sorted(helds),list(range(200)))
        fitted=p.fit(d,m,labels,groups)
        self.assertIsNotNone(fitted.pre);self.assertIsNotNone(fitted.post)
        self.assertEqual(fitted.counts["post_fixed"],sum(labels))
        self.assertEqual(fitted.counts["held_predictions"],200)
        self.assertGreater(fitted.counts["pre_fixed"],fitted.counts["pre_harmed"])
        self.assertLess(fitted.counts["pre_fixed"]+fitted.counts["pre_harmed"],200)
        z=p.Policy.from_dict(json.loads(json.dumps(fitted.to_dict())))
        self.assertEqual(p.predict_one(fitted,d[0],lambda:m[0]),p.predict_one(z,d[0],lambda:m[0]))
        frozen=json.loads(json.dumps(fitted.to_dict()))
        for k,v in (("schema","wrong"),("threshold_gt",0.49),("pre_features",[])):
            with self.assertRaises(ValueError):p.Policy.from_dict(dict(frozen,**{k:v}))
        for k,v in (("coef",[0]),("scale",[0.0]*4),("intercept",float("nan"))):
            bad=copy.deepcopy(frozen);bad["pre"][k]=v
            with self.assertRaises(ValueError):p.Policy.from_dict(bad)
        dd=d+[p.aligned_probabilities([.4,.3,.2,.1]),d[0],d[1],p.aligned_probabilities([.5,.5])]
        mm=m+[p.aligned_probabilities([.3,.4,.2,.1]),d[0],None,m[-1]]
        y=labels+[2,0,1,1]
        extra=p.fit(dd,mm,y,groups+[groups[0]]*4)
        self.assertEqual(extra.counts["post_fixed"],fitted.counts["post_fixed"])
        self.assertEqual(extra.counts["post_harmed"],fitted.counts["post_harmed"])
        self.assertEqual(extra.counts["raw_ties"],1)
        self.assertEqual(extra.counts["missing_marked"],1)

    def test_pre_targets_require_held_source_success(self):
        groups=[f"source-{i//4}" for i in range(20)]
        d=[p.aligned_probabilities([.6,.4])]*20
        m=[p.aligned_probabilities([.2,.8])]*20
        labels=[int(i//4 < 3) for i in range(20)]
        fitted=p.fit(d,m,labels,groups)
        # No features vary, so every inner decision uses only the other four source priors.
        # Holding out a pro-marked source leaves 8/16 in favor: strict threshold retains direct.
        # Holding out an anti-marked source leaves 12/16 in favor: four harms in the held source.
        self.assertEqual(fitted.counts["pre_fixed"],0)
        self.assertEqual(fitted.counts["pre_harmed"],8)
        self.assertIsNone(fitted.pre)

    def test_no_evidence_defaults_and_logistic_prior(self):
        d=[p.aligned_probabilities([.75,.25])]*6
        m=[p.aligned_probabilities([.25,.75])]*6
        a=p.fit(d,m,[1]*6,["x"]*3+["y"]*3)
        self.assertIsNone(a.pre);self.assertIsNone(a.post)
        self.assertFalse(p.predict_one(a,d[0],lambda:self.fail("marked")).request)
        a=p.fit(d,m,[1,0,0,1,1,1],["x"]*6)
        self.assertIsNone(a.pre)
        self.assertAlmostEqual(a.post.probability(p._post_features(d[0],m[0])),4/6)


if __name__ == "__main__":
    unittest.main()
