"""Verify cluster weighting, directional occlusion and same-hand linkage in MQ17."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mq17_stats import Sample, pairing, view_effects, mirror_effect, block_pairs, colors


class Identity(unittest.TestCase):
    def test_cluster_estimands(self):
        x=np.array([0.,0.,0.,1.])
        self.assertEqual(Sample(['a']*3+['b']).summary(x)['mean'],.25)
        self.assertEqual(Sample(['a']*3+['b'],True).summary(x)['mean'],.5)

    def test_same_hand_changes_image_index(self):
        hits=np.array([[True,False],[False,True]])
        pairs=np.array([[0,1]])
        self.assertEqual(pairing(hits,pairs)['same_hand_both'],1)
        self.assertEqual(pairing(hits[:,::-1],pairs)['all_four'],0)
        self.assertEqual(pairing(np.ones_like(hits),pairs)['all_four'],1)

    def test_shifts_blind_to_target(self):
        base=np.array([[-1.,1.]])
        ref=np.repeat(base[:,None,:],2,1)
        actual=ref+np.array([[[1.,1.],[-1.,-1.]]])
        r=view_effects(base,actual,ref,base)
        self.assertEqual(r['signed'][0],2)
        self.assertEqual(r['absolute_interaction'][0],0)
        self.assertEqual(r['loss_both'][0],0)
        actual=ref+np.array([[[1.,0.],[0.,-1.]]])
        r=view_effects(base,actual,ref,base)
        self.assertEqual(r['absolute_interaction'][0],1)
        self.assertEqual(r['loss_both'][0],.5)

    def test_target_signed_loss_and_tie(self):
        y=np.array([-1,1])
        base=np.tile(y[:,None],(1,2))
        ref=np.repeat(base[:,None,:],2,1)
        actual=ref.copy()
        actual[0,1]=0
        actual[1,0]=0
        r=mirror_effect(base,actual,ref,y,np.array(['a','a']),np.array([1,0]),np.array([-1,-1]))
        self.assertEqual(r['signed']['mean'],.5)
        self.assertEqual(r['proxy']['mean'],1)
        self.assertEqual(r['accuracy_loss_pp']['mean'],50)
        self.assertIsNone(r['assisted'])

    def test_one_frame_per_camera_and_lag(self):
        rows=[dict(session='s',seq=3,camera=str(c),frame=k,left=c^k,lag_us=3000)
              for k in range(2) for c in range(2)]
        a,mixed=block_pairs(rows,False)
        self.assertEqual(a.tolist(),[[0,1],[2,3]])
        self.assertTrue(mixed.all())
        self.assertEqual(block_pairs(rows,True)[0].tolist(),[[0,2],[3,1]])
        rows[0]['lag_us']=3001
        with self.assertRaises(ValueError):
            block_pairs(rows,False)

    def test_cancellation(self):
        c=np.array([[[1,-1],[1,-1]],[[1,1],[-1,1]]])
        r=colors(c,np.array([-1,1]),np.array(['a','b']))
        self.assertEqual(r['all']['both_and_correct'],1)
        self.assertEqual(r['all']['difference_pp']['mean'],50)
