"""Check MQ17 sealed-input guards and semantic remapping on synthetic scores."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mq17_score import archive, unpack
from mq17_stats import views


class Scoring(unittest.TestCase):
    def test_mapping_and_fold_lookup(self):
        keys=[[i,'original',p] for i in range(3) for p in [0,1]]
        z=np.array([[1.,3.,1.,1.,2.,2.]]*6)
        h=np.ones((6,2,1))
        weights=[(np.array([3.]),7.),(np.array([0.]),-5.)]
        a,b,c=unpack(keys,z,h,3,weights,[1,0])
        self.assertEqual(list(a[0]['original']),[-5,-5])
        self.assertEqual(list(a[1]['original']),[10,10])
        self.assertEqual(list(b[0]['original']),[2,-2])
        np.testing.assert_allclose(c[0]['original'],[1,1])

    def test_wrong_seal(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'unit'
            p.mkdir()
            (p/'seal.json').write_text(json.dumps(dict(n=6640,files={},visual=10)))
            with self.assertRaises(ValueError):
                archive(Path(tmp),'unit',[])

    def test_wrong_both_views_tracked(self):
        rows=[dict(session='s',seq=2,frame=5,camera=k,lag_us=5,left=k) for k in (0,1)]
        items=[]
        for s in [1,-1]:
            v=s*np.array([1,-1])
            items.append(dict(original=v,hand0=v,hand1=v,hand_ref0=v,hand_ref1=v))
        a=views(items,rows,False)
        self.assertEqual(a['neither'],2)
        self.assertEqual(a['paired']['same_hand_neither'],2)
        self.assertEqual(a['paired']['all_four'],0)
        self.assertEqual(a['mixed']['pairs'],0)
