"""Synthetic tests for the shared finite-action answer head, sampling trace and reference contract."""

import json
import unittest

import numpy as np

from mirrorframe import native_outcome_bandit as bandit


class OutcomeHeadTest(unittest.TestCase):
    @staticmethod
    def examples():
        labels = [i % (2 if i%3 else 4) for i in range(67)]
        x, base = [], []
        for i,y in enumerate(labels):
            n = 2 if i%3 else 4
            x.append([[int(j==y), i, (-1)**j] for j in range(n)])
            base.append([0.]*n)
        return base,x,labels

    def test_gradient_matches_exact_enumeration_and_sign(self):
        p=np.array([[.25,.75,0.,0.],[.25,.25,.25,.25]])
        y=np.array([0,2])
        counts=np.array([[2,6,0,0],[2,2,2,2]])
        derivative=bandit._policy_loss_derivative(p,y,counts)
        expected=p.copy()
        expected[np.arange(2),y]-=1.
        expected*=p[np.arange(2),y,None]
        np.testing.assert_allclose(derivative,expected)
        self.assertTrue((derivative[np.arange(2),y]<0).all())

    def test_sampled_reward_replay_and_paired_order(self):
        b,x,y=self.examples()
        seed=bandit.SEEDS[0]
        rl,tr=bandit.fit(b,x,y,method="RL",seed=seed)
        _,ce=bandit.fit(b,x,y,method="CE",seed=seed)
        again,tr2=bandit.fit(b,x,y,method="RL",seed=seed)
        self.assertEqual(tr.to_dict(),tr2.to_dict())
        self.assertEqual(rl.to_dict(),again.to_dict())
        self.assertEqual(tr.summary()["order_sha256"],ce.summary()["order_sha256"])
        self.assertEqual([s["rows"] for s in tr.steps],[s["rows"] for s in ce.steps])
        self.assertEqual(tr.summary()["initial_argmax_matches"],len(b))
        self.assertEqual(tr.summary()["sampled_answers"],len(b)*8*8)
        self.assertEqual(tr.summary()["updates"],8*3)
        self.assertEqual(ce.summary()["sampled_answers"],0)
        self.assertGreater(tr.summary()["final_weight_l2"],0.)
        self.assertEqual(tr.steps[0]["weights_before"],[0.,0.,0.])
        rng=np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
        rewards=0
        for s in tr.steps:
            for i,a,c,reward,p in zip(s["rows"],s["actions"],s["counts"],s["reward_bits"],s["probabilities"]):
                actual=list(a);cdf=np.cumsum(p);cdf[-1]=1.
                replay=np.searchsorted(cdf,rng.random(8),side="right")
                np.testing.assert_array_equal(actual,replay)
                np.testing.assert_array_equal(c,np.bincount(actual,minlength=len(p)))
                np.testing.assert_array_equal(reward,np.array(actual)==y[i])
                rewards+=sum(reward)
        self.assertEqual(rewards,tr.summary()["correct_samples"])
        self.assertGreater(np.mean([rl.probabilities(a,f)[t] for a,f,t in zip(b,x,y)]),.5)

    def test_scaler_equal_question_weight_and_zero_parent(self):
        b=[[1.,-1.],[0.,1.,3.,2.]]
        x=[[[1.,9.],[-1.,9.]],[[3.,18.],[-3.,18.],[3.,18.],[-3.,18.]]]
        head,trace=bandit.fit(b,x,[0,2],method="RL",seed=bandit.SEEDS[1])
        np.testing.assert_allclose(head.scale,[np.sqrt(5),1.])
        zero=bandit.Head(head.scale,(0.,0.))
        for a,f in zip(b,x):np.testing.assert_array_equal(zero.logits(a,f),a)
        reloaded=bandit.Head.from_dict(json.loads(json.dumps(head.to_dict(),allow_nan=False)))
        np.testing.assert_array_equal(reloaded.logits(b[1],x[1]),head.logits(b[1],x[1]))
        self.assertEqual(trace.summary()["updates"],8)
        with self.assertRaises(ValueError):
            bandit.Head.from_dict(dict(schema="other",scale=[1],weights=[2]))

    def test_choice_permutation_streaming_and_pad(self):
        b,x,y=self.examples()
        collected=[]
        head,trace=bandit.fit(b,x,y,method="CE",seed=bandit.SEEDS[2],keep_steps=False,on_step=collected.append)
        self.assertFalse(trace.steps)
        self.assertEqual(len(collected),trace.summary()["updates"])
        order=[2,3,0,1]
        np.testing.assert_allclose(head.probabilities(np.asarray(b[0])[order],np.asarray(x[0])[order]),
                                   head.probabilities(b[0],x[0])[order])
        self.assertTrue(all(len(p)==len(b[i]) for s in collected for i,p in zip(s["rows"],s["probabilities"])))


if __name__=="__main__":
    unittest.main()
