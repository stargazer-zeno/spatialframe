"""Verify categorical RL objective, zero-variance behavior and reference KL.

Usage: unittest discovery. Compares analytic sampled categorical gradients
against autograd; real LoRA sampling/update/reload is verified by the pilot.
"""
import unittest
import torch
from mirrorframe.answer_bandit import loss_rl
from mirrorframe.pipeline_training import advantages


class AnswerBanditTests(unittest.TestCase):
    def test_policy_gradient_matches_categorical_score(self):
        logits=torch.tensor([.4,-.2,.1],dtype=torch.float64,requires_grad=True);current=logits.log_softmax(0);old=current.detach().clone();actions=[0,1,0,2];adv,_=advantages([1.,0.,1.,0.])
        loss,kl,ratio=loss_rl(current,old,old,actions,adv);loss.backward()
        expected=torch.zeros(3,dtype=torch.float64)
        for action,a in zip(actions,adv):
            one=torch.zeros(3,dtype=torch.float64);one[action]=1.;expected-=a*(one-old.exp())/4
        self.assertTrue(torch.allclose(logits.grad,expected,atol=1e-8));self.assertAlmostEqual(float(kl),0.);self.assertTrue(torch.equal(ratio,torch.ones(4,dtype=torch.float64)))

    def test_zero_reward_variance_has_no_reward_gradient(self):
        logits=torch.tensor([.1,.2,.3],dtype=torch.float64,requires_grad=True);lp=logits.log_softmax(0);adv,std=advantages([1.,1.,1.,1.]);loss,_,_=loss_rl(lp,lp.detach(),lp.detach(),[0,1,2,0],adv);loss.backward()
        self.assertEqual(std,0.);self.assertLess(float(logits.grad.abs().max()),1e-12)

    def test_reference_kl_is_exact_and_nonnegative(self):
        current=torch.tensor([.6,.3,.1],dtype=torch.float64).log();ref=torch.tensor([.2,.5,.3],dtype=torch.float64).log();loss,kl,_=loss_rl(current,current,ref,[0,0,0,0],[0.,0.,0.,0.])
        self.assertGreater(float(kl),0.);self.assertAlmostEqual(float(loss),float(.02*(ref.exp()*(ref-current)).sum()))
