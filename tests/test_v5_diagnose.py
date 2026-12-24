"""Run unittest discovery to verify v5 oracle substitutions and sealed prediction replay."""
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import v5_diagnose as diagnostic


class Replacements(unittest.TestCase):
    def test_orthogonal_roles(self):
        d=torch.tensor([[[1.,0.],[0.,1.]]])
        f=torch.tensor([[[.6,.8],[-.6,.8]]])
        td=d.repeat_interleave(2,1)[:,None].expand(-1,2,-1,-1)
        tf=f.repeat(1,2,1)[:,None].expand_as(td)
        state=torch.stack([td,-tf],dim=-2)
        cos,subs=diagnostic.replace(state,d,f)
        expected=torch.tensor([[[1,0,1,1],[1,1,0,1]]])
        self.assertTrue(torch.equal(subs['true_both'],expected))
        self.assertTrue(torch.equal(subs['true_displacement'],1-expected))
        self.assertTrue(torch.equal(subs['true_heading'],expected))
        self.assertAlmostEqual(cos['mean_heading_cos'],-1)
        self.assertEqual(diagnostic.metrics(expected,expected)['four'],2)

    def test_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'p.jsonl'
            path.write_text('{"id":"x","pred":[[1,1,1,1],[0,0,0,0]]}\n')
            pred=torch.tensor([[[1]*4,[0]*4]])
            hashes={path.name:diagnostic.vp.digest(path)}
            diagnostic.verify_rows(path,['x'],pred,hashes)
            with self.assertRaises(ValueError):
                diagnostic.verify_rows(path,['x'],1-pred,hashes)
            with self.assertRaises(ValueError):
                diagnostic.verify_rows(path,['x'],pred,{path.name:'changed'})
