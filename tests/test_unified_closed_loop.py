"""Check action balancing, online joint rewards and exact same-view supervised replay."""
import sys
from contextlib import ExitStack
from tempfile import TemporaryDirectory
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

class CheckpointReplayTest(unittest.TestCase):
    def test_real_trainer_recovers_next_sampled_update_on_cpu(self):
        # Exercise the production optimizer, checkpoint, sampler and batch cursor.
        # A tiny deterministic CPU model isolates restoration from GPU BF16 kernel variation.
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.language_model=torch.nn.Module()
                self.language_model.lora_B=torch.nn.Parameter(torch.zeros(2))
            def save_pretrained(self,dest):
                dest.mkdir(exist_ok=True)
                torch.save(self.state_dict(),dest/"adapter_model.safetensors")
        def tiny_forward(model,proc,x):
            return model.language_model.lora_B + torch.tensor([0.,.2] if x["image"]=="raw" else [.25,0.])
        class Interrupted(Exception):pass
        with TemporaryDirectory() as temp, ExitStack() as stack:
            root=Path(temp)
            init=root/"parent";init.mkdir()
            (init/"adapter_model.safetensors").write_bytes(b"deterministic test fixture")
            cfg=dict(temperature=.8,draws=8,beta=.02,paired_lr=3e-6,warmup=8,paired_batch=4)
            for key,fn in [("prepared",lambda r:cfg),("checked_parent",lambda r:init),
                           ("start_model",lambda *a:(Tiny(),None)),("forward",tiny_forward)]:
                stack.enter_context(patch.object(trainer,key,fn))
            stack.enter_context(patch.object(torch.cuda,"get_rng_state",lambda:torch.get_rng_state()))
            stack.enter_context(patch.object(torch.cuda,"set_rng_state",lambda v:None))
            stack.enter_context(patch.object(torch.cuda,"max_memory_allocated",lambda:0))
            seed=trainer.FIRST_SEED
            dirs=[root/"continuous",root/"resumed"]
            rows=[dict(input=dict(id=str(i),image="raw",observation="marked",crop=None,question="Which?",options=["A. L","B. R"]),
                       answer="AB"[i%2],action=None) for i in range(8)]
            for run in dirs:
                run.mkdir()
                trainer.atom(run/"protocol.json",cfg)
                trainer.write_jsonl(run/"hard.jsonl",rows)
                trainer.atom(run/"references.json",dict(parent=trainer.sha256(init/"adapter_model.safetensors"),
                    protocol=trainer.sha256(run/"protocol.json"),rows=[dict(id=r["input"]["id"],logits=[[0.,0.]]*3) for r in rows]))
            trainer.train(dirs[0],"rl",seed,smoke=True)
            original_atom=trainer.atom
            def interrupt_on_second_batch(path,value):
                if path.name=="0002.json":raise Interrupted()
                return original_atom(path,value)
            with patch.object(trainer,"atom",interrupt_on_second_batch), self.assertRaises(Interrupted):
                trainer.train(dirs[1],"rl",seed,smoke=True)
            finish=[r/f"smoke_rl_{seed}" for r in dirs]
            first=torch.load(finish[1]/"resume.pt",weights_only=False)
            self.assertEqual(first["step"],1)
            trainer.train(dirs[1],"rl",seed,smoke=True)
            logs=[trainer.read(r/"steps/0002.json") for r in finish]
            self.assertEqual(logs[0],logs[1])
            a,b=[torch.load(r/"resume.pt",weights_only=False) for r in finish]
            self.assertTrue(torch.equal(a["rng"],b["rng"]))
            for k in a["weights"]:self.assertTrue(torch.equal(a["weights"][k],b["weights"][k]))
            for k in a["opt"]["state"]:
                for v in a["opt"]["state"][k]:
                    self.assertTrue(torch.equal(a["opt"]["state"][k][v],b["opt"]["state"][k][v]))
