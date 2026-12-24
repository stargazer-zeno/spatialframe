"""Run unittest discovery to check v5 public input isolation, axes and scene shards.

Only local synthetic records and tiny role lists are used. No accelerator is required.
"""
import json
from pathlib import Path
import tempfile
import unittest
from scripts.v5_features import questions, read_public, partition
from scripts.v5_score import score


class PublicInput(unittest.TestCase):
    def test_single_query(self):
        prompts = questions(['blue', 'red', 'yellow'])
        self.assertEqual(len(set(prompts)), 8)
        for i, q in enumerate(prompts):
            origin, heading = [('blue','blue'), ('blue','red'), ('red','blue'), ('red','red')][i % 4]
            self.assertIn('center of the '+origin+' car', q)
            self.assertIn('arrow on the '+heading+' car', q)
            self.assertIn('Is the yellow car', q)
            self.assertEqual('front or back' in q, i < 4)
        self.assertEqual(prompts[0], questions(['blue','green','yellow'])[0])
        with self.assertRaises(ValueError):
            questions(['red', 'red', 'yellow'])

    def test_shards(self):
        scenes = list(range(17))
        self.assertEqual(sum([partition(scenes,r,4) for r in range(4)], []),scenes)
        for i,w in ((-1,2),(1,1),(0,18)):
            with self.assertRaises(ValueError):
                partition(scenes,i,w)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'public').mkdir()
            path = root/'public/train.jsonl'
            row = dict(id='S', group='S', roles=['red','blue','green'], image='images/1.png')
            path.write_text(json.dumps(row))
            self.assertEqual(read_public(root,'train',1), [row])
            with self.assertRaises(ValueError):
                read_public(root,'train',2)
            for change in (dict(y=1), dict(benchmark='x'), dict(image='../1.png')):
                path.write_text(json.dumps({**row,**change}))
                with self.assertRaises(ValueError):
                    read_public(root,'train',1)

    def test_own_and_cross(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gold = dict(id='S', group='S', roles=['red','blue','green'],
                        d=[[1,0],[0,1]], f=[[.6,.8],[-.6,.8]], y=[[1,0,1,1],[1,1,0,1]])
            (root/'g').write_text(json.dumps(gold))
            (root/'p').write_text(json.dumps(dict(id='S',pred=[[1]*4,[None,1,0,1]])))
            m=score(root/'g',['model='+str(root/'p')],bootstrap=10)['metrics']
            for k in ('own_only','own_pair','cross_pair','constant_valid'):
                self.assertEqual(m[k]['scores']['model']['count'],1)
            self.assertEqual(m['axis_four']['scores']['model']['count'],0)
