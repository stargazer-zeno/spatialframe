"""Check action balancing, online joint rewards and exact same-view supervised replay."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import unified_closed_loop_train as trainer
from unified_closed_loop_eval import prediction
from annotation.native_official import rotated, score


class ClosedLoopTest(unittest.TestCase):
    def setUp(self):
        self.x=dict(id="1",image="raw",crop=[0,0,4,4],observation="marked",question="Which?",
                    options=["A. Left","B. Right"])
        self.params={name:torch.tensor([0.,0.],requires_grad=True) for name in ("route","raw","marked")}
        def forward(model,proc,row):
            if row["options"]==trainer.route_prompt(self.x)["options"]:
                self.assertIsNone(row["crop"])
                self.assertEqual(row["image"],"raw")
                return self.params["route"]
            self.assertEqual(row["crop"],None if row["image"]=="raw" else self.x["crop"])
            return self.params[row["image"]]
        self.mock=patch.object(trainer,"forward",forward)
        self.mock.start()
        self.addCleanup(self.mock.stop)

    def test_class_weight_changes_only_action_gradient(self):
        cfg=dict(balanced_weights=[594/972,594/216])
        self.assertAlmostEqual(486*cfg["balanced_weights"][0],108*cfg["balanced_weights"][1])
        for action in (0,1):
            for v in self.params.values():v.grad=None
            target=dict(id="1",action="tool" if action else "answer",answer="B")
            loss,_=trainer.balanced_example(None,None,dict(input=self.x,target=target),cfg)
            loss.backward()
            self.assertAlmostEqual(self.params["route"].grad.abs()[0].item(),.25*cfg["balanced_weights"][action])
            self.assertAlmostEqual(self.params["marked" if action else "raw"].grad.abs()[0].item(),.25)

    def test_replay_and_unavailable_fallback(self):
        cfg=dict(draws=8,temperature=.8,beta=.02)
        for observation in ("marked",None):
            x=dict(self.x,observation=observation)
            pair=dict(input=x,action=None,answer="B")
            rng=torch.Generator().manual_seed(5)
            ref=[[0.,0.]]*3
            rl,roll=trainer.paired_example(None,None,pair,cfg,ref,rng,None)
            self.assertEqual(set(roll["moves"]),{0,1})
            self.assertEqual(roll["rewards"],[int(a==1) for a in roll["picks"]])
            self.assertGreater(roll["std"],0)
            rl.backward()
            self.assertGreater(self.params["raw"].grad.norm().item(),0)
            _,ce=trainer.paired_example(None,None,pair,cfg,ref,rng,roll)
            self.assertEqual(ce["moves"],roll["moves"])
            self.assertEqual(ce["answer_logp"].keys(),roll["answer_logp"].keys())
            self.assertEqual(len(ce["answer_logp"]),2 if observation else 1)

    def test_per_rotation_grading(self):
        options=["A. Left","B. Right"]
        self.assertEqual(rotated(options,1),["A. Right","B. Left"])
        gold=[dict(id="q",n=2,answer="A",family="human2")]
        pred=[dict(id="q",shift=i,prediction=prediction(v)) for i,v in enumerate(([0.,0.],[0.,1.]))]
        self.assertEqual(score(gold,pred,circular=True)["correct"],1)
        pred[1]["prediction"]="A"
        self.assertEqual(score(gold,pred,circular=True)["correct"],0)
