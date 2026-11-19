"""Audit native option scoring, including fallback, permutations and incomplete runs."""
import runpy
import unittest
from pathlib import Path

module = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/annotation/native_official.py'))
score, rotated = module['score'], module['rotated']


class NativeScore(unittest.TestCase):
    def test_permutations(self):
        gold = [dict(id=i, n=n, answer=a, family=f) for i,(n,a,f) in enumerate([(2,'B','human2'),(2,'A','animal2'),(4,'D','animal4')])]
        predictions = [dict(id=i,shift=k,prediction=a,tool='fallback') for i,answers in enumerate(['BA','AB','DCBA']) for k,a in enumerate(answers)]
        self.assertEqual(rotated(['A. one','B. two','C. three','D. four'],2),['A. three','B. four','C. one','D. two'])
        self.assertEqual(score(gold,predictions,True)['correct'],3)
        predictions[-1]['prediction']='invalid'
        self.assertEqual(score(gold,predictions,True)['correct'],2)
        self.assertEqual(score(gold,[r for r in predictions if not r['shift']])['correct'],3)
        for bad in (predictions[:-1], predictions+predictions[:1]):
            with self.assertRaises(ValueError): score(gold,bad,True)
