"""Exercise reward, tool isolation, GRPO ratios and route swaps before real training.

Uses tiny CPU tensors and fabricated paths. No training or evaluation data is read.
"""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from interactive_grpo_eval import decide
from interactive_grpo_cost import state_counts
from interactive_grpo_credit import logit_gradients
from interactive_grpo_train import anchor, shaped_reward, state_loss, view
from verify_interactive_grpo_sampling import draw


class InteractiveGrpoTest(unittest.TestCase):
    def test_forward_cost_counts_distinct_paths_even_on_the_same_fallback_image(self):
        moves = [1, 0, 0, 1, 1, 0, 0, 0]
        self.assertEqual(state_counts(dict(moves=moves, available=False)), {"route": 1, "direct": 2})
        self.assertEqual(state_counts(dict(moves=moves, available=True)), {"route": 1, "direct": 1, "marked": 1})
        self.assertEqual(state_counts(dict(moves=[1]*8, available=True)), {"route": 1, "marked": 1})

    def test_sampling_replay_excludes_underdetermined_answers_and_preserves_rng(self):
        original=torch.Generator().manual_seed(42)
        replay=torch.Generator().manual_seed(42)
        p=torch.tensor([.25,.25,.25,.25])
        one=torch.multinomial(p,1,True,generator=original).tolist()
        self.assertEqual(draw(replay,one,[float(p[one[0]].log())],4,None),0)
        pair=torch.tensor([.4,.6])
        moves=torch.multinomial(pair,8,True,generator=original).tolist()
        logs=pair.log()[moves].tolist()
        self.assertEqual(draw(replay,moves,logs,2,None),8)
        self.assertTrue(torch.equal(original.get_state(),replay.get_state()))
        with self.assertRaises(ValueError):
            draw(torch.Generator(),[0,0],[-.7,-.9],2,None)

    def test_saved_draws_recover_actual_tool_and_answer_logit_gradient_norms(self):
        for n,ids in ((2,[1,1,1]),(4,[0,0,1]),(4,[0,1,2])):
            logits=torch.tensor([.9,-.4,1.,.5][:n],dtype=torch.float64,requires_grad=True)
            logp=(logits/.8).log_softmax(0)
            adv=torch.tensor([.5,-1.2,.4],dtype=torch.float64)
            ratios=(logp[ids]-logp[ids].detach()).exp()
            task=-(ratios*adv).sum()/16
            ref=torch.zeros_like(logits)
            ref[1]=1/.8
            kl=.02*len(ids)/16*(logp.exp()*(logp-ref.log_softmax(0))).sum()
            gt=torch.autograd.grad(task,logits,retain_graph=True)[0]
            gk=torch.autograd.grad(kl,logits)[0]
            measured,k=logit_gradients(ids,logp[ids].detach().tolist(),adv.numpy(),n,1)
            self.assertAlmostEqual(measured,gt.abs().sum().item(),places=8)
            if n-len(set(ids))>1:
                self.assertIsNone(k)
            else:
                self.assertAlmostEqual(k,gk.abs().sum().item(),places=8)

    def test_reward_symmetry_and_terminal_credit(self):
        for move in (0,1):
            direct,asked=(1,0) if move else (0,1)
            self.assertEqual(shaped_reward(True,move,direct,asked,0),1.1)
            self.assertEqual(shaped_reward(False,move,direct,asked,0),0.)
            self.assertEqual(shaped_reward(True,1-move,direct,asked,0),1.)
            self.assertEqual(shaped_reward(True,move,0,0,0),1.)
            self.assertEqual(shaped_reward(True,move,1,1,0),1.)

    def test_two_visits_use_the_saved_behavior_probability(self):
        initial=torch.tensor([4.,-2.])
        updated=initial.clone().requires_grad_()
        lp=anchor(updated,initial.tolist(),1)
        self.assertEqual(lp.argmax().item(),1)
        original=lp.detach().tolist()
        loss,kl,ratio=state_loss(lp,[0,1],original,[1.,-1.],1)
        self.assertTrue(torch.equal(ratio,torch.ones(2)))
        self.assertAlmostEqual(kl.item(),0.,places=6)
        loss.backward()
        self.assertLess(updated.grad[0].item(),0)
        changed=anchor(updated.detach()+torch.tensor([1.,0.]),initial.tolist(),1)
        _,_,ratio=state_loss(changed,[0,1],original,[1.,-1.],1)
        self.assertGreater(ratio[0].item(),1.2)

    def test_skip_and_unavailable_do_not_render_annotations(self):
        row=dict(question="Which ear?",options=["A","B"],image="raw",crop=[1,2,3,4],
                 observation="mark",answer=1,status="ok",source_group="private")
        for state in ("direct","route"):
            result=view(row,state)
            self.assertEqual(result["image"],"raw")
            self.assertFalse(result.get("crop"))
            self.assertFalse({"answer","observation","status","source_group"} & result.keys())
        self.assertEqual(view(row,"marked")["crop"],row["crop"])
        self.assertEqual(view(dict(row,observation=None),"marked")["image"],"raw")

    def test_initial_readout_and_route_only_swap(self):
        for default in range(4):
            self.assertEqual(decide([20,4,-3,1],[20,4,-3,1],default),default)
        learned=decide([0,2],[0,0],0)
        frozen_answers=[1,0]
        self.assertNotEqual(frozen_answers[0],frozen_answers[learned])
