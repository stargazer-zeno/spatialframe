"""Synthetic tests for MQ16 patch effects and out-of-fold replay. Use unittest discover."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq16_checks import rank, replay
from mq16_fit import regress
from mq16_features import MODES
from mq16_transfer import analyze,difference


class Transfer(unittest.TestCase):
    def test_control_and_direction(self):
        rows=[dict(question=str(i//2)) for i in range(8)]
        y=np.tile([-1,1],4)
        b=y.copy()
        b[4:]=-b[4:]
        old=np.stack([np.zeros_like(b),b],axis=1)
        record=dict(selected=np.arange(8),donor=np.arange(8)^1,
                    scores=np.stack((old,old,old,-old,old)),
                    relative=np.zeros(8),norm_ratio=np.ones(8))
        obj=analyze(rows,y,old[None,:,:],record)
        self.assertEqual(obj["late"]["follow_prediction"]["ci"],[1,1])
        self.assertEqual(obj["late"]["margin_toward_label"]["effect"],0)
        self.assertEqual(obj["mid"]["follow_prediction"]["effect"],0)
        self.assertEqual(obj["mid"]["changed_on_same_label"]["n"],0)

    def test_no_selected_edges(self):
        self.assertIsNone(difference([],[],[])["ci"])

    def test_macro_rank_and_ties(self):
        rows=[dict(question=q,options=["x","y"]) for q in "aaabbb"]
        y=np.array([-1,1,1,-1,-1,1])
        margins=dict(perfect=y,ties=np.zeros(6),wrong=-y)
        r=rank(rows,y,margins)
        self.assertEqual(r["comparisons"],4)
        self.assertEqual([r["scores"][k]["auc"] for k in margins],[1,.5,0])

    def test_replay_detects_weight_flip(self):
        h=np.random.default_rng(2).normal(size=(len(MODES),24,3,20))
        y=np.tile([-1,-1,1,1,1,-1],4)
        folds=np.arange(24)%4
        m,w=regress(h,y,folds)
        self.assertLess(replay(h,w,m,folds),1e-7)
        w["pen_X_2"]*=-1
        with self.assertRaises(ValueError):
            replay(h,w,m,folds)
