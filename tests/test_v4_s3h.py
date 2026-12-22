"""Test S3h alignment, source resampling, paired accounting and staging.

Run with unittest discovery and src:scripts on PYTHONPATH. All input records
are synthetic. No model or GPU is required.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from v4_s3_score import paired
from v4_s3h_overlap import align, clustered, compare, pair_report
from v4_s3h_pairs import compare as decompose, profile
from v4_s3h_stage import copy_files


class Match(unittest.TestCase):
    def test_same_question_required(self):
        question=dict(question='Q',options=['on the left','on the right'])
        item=dict(subset='orientation_on_the_left',assets=[dict(image_sha256='a')],
                  group='g',train_overlap=False)
        q=dict(sha='a',group='g',relation='REL_LR',query=question)
        align(q,item,question)
        for bad in [dict(q,sha='b'),dict(q,group='z'),dict(q,relation='REL_VIS'),
                    dict(q,query=dict(question,options=list(reversed(question['options']))))]:
            with self.assertRaises(ValueError):
                align(bad,item,question)
        with self.assertRaises(ValueError):
            align(q,dict(item,train_overlap=True),question)

    def test_group_intervals_agree(self):
        a,b=np.array([1,0,1,0]),np.array([0,0,1,1])
        groups=['a','a','a','b']
        q=clustered(groups,a-b)
        r=paired(groups,a,b,np.ones(4,dtype=int))
        self.assertEqual(q['ci95_pp'],r['ci95_pp'])
        self.assertEqual(q['net_pp'],0)

    def test_shared_seeds_are_not_extra_items(self):
        ids=['a','b']
        hits={'none':np.array([[1],[0]]),'probe':np.array([[1,1,0],[0,0,1]])}
        r=compare(ids,{i:dict(group=i) for i in ids},{},hits)
        self.assertEqual(r['probe']['correct'],[1,1,1])
        self.assertAlmostEqual(r['probe']['posterior_minus']['net_pp'],0)

    def test_double_miss_with_absences(self):
        ids=list('abcdef')
        index={i:dict(group=j//2) for j,i in enumerate(ids)}
        gold=dict.fromkeys(ids,0)
        pairs=[('a','b'),('c','d'),('e','f')]
        rows={i:dict(none=x,control=y) for i,x,y in zip(ids,[0,0,1,1,-1,1],[0,1,1,0,1,1])}
        p=decompose(pairs,rows,gold,index,'control')
        self.assertEqual(p['delta_hits'],0)
        self.assertEqual(p['delta_neither'],1)
        self.assertEqual(p['posterior']['both_valid_wrong'],1)
        self.assertEqual(p['posterior']['neither'],2)
        self.assertEqual(p['all_four_valid']['n'],2)
        self.assertEqual(p['posterior_rows_control_columns'],[[1,1,0],[0,0,0],[0,1,0]])

    def test_dont_cross_seed_predictions(self):
        ids=['a','b']
        hits={'none':np.array([[1],[1]]),'probe':np.array([[1,0,1],[0,1,1]])}
        index={i:dict(group=0) for i in ids}
        r=pair_report(ids,[('a','b')],hits,index,{'a':0,'b':1})
        self.assertEqual(r['change']['scores']['probe']['correct'],[0,0,1])
        with self.assertRaises(ValueError):
            pair_report(ids,[('a','b')]*2,hits,index,{'a':0,'b':1})


class LocalCopy(unittest.TestCase):
    def test_only_manifest_files(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            dest=root/'out'
            dest.mkdir()
            (root/'one').write_bytes(b'x')
            (root/'another').write_bytes(b'y')
            copy_files(root,dest,{'one':{'size':1}})
            self.assertEqual([p.name for p in dest.iterdir()],['one'])
            self.assertEqual((dest/'one').read_bytes(),b'x')
            with self.assertRaises(FileExistsError):
                copy_files(root,dest,{'one':{'size':1}})

    def test_reject_nonlocal_and_wrong_size(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'one').write_bytes(b'x')
            (root/'link').symlink_to(root/'one')
            for name in ('../one','link','one','no_such_file'):
                with self.assertRaises(ValueError):
                    copy_files(root,root,{name:{'size':3 if name=='one' else 1}})
