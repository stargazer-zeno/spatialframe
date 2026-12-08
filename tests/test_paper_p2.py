"""Test conservative local overrides, P2 crop coordinates and source-held-out fitting.

Run with unittest discovery. Uses synthetic inputs without data or model access.
"""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_p1_local_readout import safe_prediction
from paper_p1_ablate import gate
from paper_p2_evidence import zoom
from paper_p2_gate import fit_gate,FEATURES


class PaperP2Test(unittest.TestCase):
    def test_crop_context_preserves_target_at_boundary(self):
        self.assertIsNone(zoom(None))
        np.testing.assert_allclose(zoom([0,.25,.2,.75]),[0,.075,.27,.925])

    def test_conflict_and_split_rotation_return_original(self):
        opts=['A. Left','B. Right']
        direct=gate.rotations([[3,0],[0,3]])
        supported=gate.rotations([[0,3],[3,0]])
        split=gate.rotations([[0,3],[0,1]])
        d=dict(side='right',match=None,available=True)
        self.assertEqual(safe_prediction(opts,direct,supported,d),1)
        self.assertEqual(safe_prediction(opts,direct,split,d),0)
        self.assertEqual(safe_prediction(opts,direct,supported,dict(d,low_confidence=True)),0)

    def test_oof_prediction_is_independent_of_held_answers(self):
        rows=[dict(group=str(i//2),features=[float(i%3)]*len(FEATURES),eligible=True,
                   gold=i%2,new=[1,1],init=[0,0]) for i in range(20)]
        folds=list(gate.group_folds([r['group'] for r in rows]))
        fit_gate(rows,folds)
        held=folds[0][1]
        before=[rows[i]['gate_value'] for i in held]
        for i in held:rows[i]['gold']=1-rows[i]['gold']
        fit_gate(rows,folds)
        np.testing.assert_array_equal(before,[rows[i]['gate_value'] for i in held])
