"""Synthetic probe checks, including a tiny BF16 final layer on CPU.

Run unittest discover -s tests -p 'test_mq144*.py'. Does not use model files.
"""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq144_inputs import layouts
from mq144_probe import forward,project,schedule,CONTEXT,columns


class LayoutTest(unittest.TestCase):
    def test_order_and_reuse(self):
        calls=[]
        def mock(group,pad):
            calls.append((group,pad))
            return list(group)
        result=schedule([1882,1882,1903,1903],2,mock)
        self.assertEqual(result["mixed"],[0,1,2,3])
        self.assertEqual(result["copies"],[0,1])
        self.assertIn(((0,1,0,0),1903),calls)
        self.assertIn(((0,1),1882),calls)
        self.assertIn(((0,1),1903),calls)
        self.assertEqual(len(calls),6)
        calls.clear()
        schedule([100,100],2,mock)
        self.assertEqual(len(calls),3)

    def test_split(self):
        t=layouts([3400]*2+[3420]*4,2)
        self.assertEqual(t["mixed"],[((0,1,2,3),3420),((4,5),3420)])
        self.assertEqual(t["single"],[((0,),3400),((1,),3400)])
        with self.assertRaises(ValueError):
            layouts([4096,4096],2)

    def test_precision_tie(self):
        import torch
        h=torch.tensor([[1.,1.]],dtype=torch.bfloat16)
        w=torch.ones(12,2)
        w[1,1]=1.0078125
        native=(h.float()@w.T).bfloat16()
        row,=project(h,native,w)
        self.assertEqual(row["rounded"],row["native"])
        self.assertEqual(row["native"][0],row["native"][1])
        self.assertGreater(row["fp"][1],row["fp"][0])

    def test_hook(self):
        import torch
        class Fixture(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head=torch.nn.Linear(4,13000,bias=False,dtype=torch.bfloat16)
            def get_input_embeddings(self):
                return lambda x:torch.zeros((*x.shape,4),dtype=torch.bfloat16)
            def forward(self,inputs_embeds,**kwargs):
                return SimpleNamespace(logits=self.lm_head(inputs_embeds.sum(1,keepdim=True)))
        lm=Fixture()
        w=lm.lm_head.weight[columns("iv")].detach().float()
        vis=torch.zeros(2,1,4,dtype=torch.bfloat16)
        vis[1]=1
        with torch.inference_mode():
            a,b=forward(lm,SimpleNamespace(pad_token_id=9),[[CONTEXT,8],[CONTEXT]],
                        [0,1],vis,(1,0),3,w)
        self.assertFalse(lm.lm_head._forward_pre_hooks)
        self.assertNotEqual(a["hidden"],b["hidden"])
        self.assertEqual(b["native"],[0]*12)
        self.assertEqual(a["native"],a["rounded"])


if __name__=="__main__":
    unittest.main()
