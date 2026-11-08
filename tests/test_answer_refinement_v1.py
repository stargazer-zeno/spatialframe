"""Check fixed warm-start comparison boundaries and objective reuse.

Usage: unittest discovery; synthetic logits and paired seed ordering only.
"""
import unittest
import torch
from mirrorframe.answer_refinement_v1 import learning_rate,SEEDS,order_ids
from mirrorframe.answer_refinement_v1_train import objective
from mirrorframe.answer_bandit_v2_train import objective as original

class RefinementTests(unittest.TestCase):
    def test_fixed_schedule(self):
        self.assertEqual(SEEDS,(20261124,20261125,20261126))
        self.assertEqual(learning_rate(8,1e-5),1e-5)
        self.assertEqual(learning_rate(102,1e-5),0.)
        self.assertEqual(sum(learning_rate(i,1e-5)>0 for i in range(1,103)),101)
    def test_objective_and_gradient_unchanged(self):
        a=torch.tensor([.2,.4,-.1],requires_grad=True);b=a.detach().clone().requires_grad_();ref=torch.log_softmax(torch.tensor([.3,.2,.1]),0);old=torch.log_softmax(a.detach(),0);actions=[0,1,1,2];adv=[-.5,.5,.5,-.5]
        x=objective(torch.log_softmax(a,0),old,ref,actions,adv,.02)[0];y=original(torch.log_softmax(b,0),old,ref,actions,adv,.02)[0];x.backward();y.backward();self.assertTrue(torch.equal(a.grad,b.grad));self.assertGreater(float(a.grad.norm()),0.)
    def test_same_order_for_paired_arms(self):
        rows=[{'question_id':str(i)} for i in range(408)]
        for seed in SEEDS:self.assertEqual(order_ids(rows,seed,1),order_ids(list(reversed(rows)),seed,1))
