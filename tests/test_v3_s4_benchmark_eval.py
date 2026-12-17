"""Offline S4 scoring tests. Use unittest discovery with src:scripts on PYTHONPATH."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from v3_s4_evaluate import all_correct, ci_matrix, complete_units, error_bucket, preflight, protocol_members


class BenchmarkEvaluation(unittest.TestCase):
    def test_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            reports=root/'reports'
            protocol=reports/'v3_s1_up_sympl/protocol_eval_v3.json'
            protocol.parent.mkdir(parents=True)
            protocol.write_bytes(b'{}')
            def sha(p):
                return hashlib.sha256(p.read_bytes()).hexdigest()
            runs=[root/str(i) for i in range(3)]
            pins={}
            for i in range(4):
                seal={}
                if i:
                    runs[i-1].mkdir()
                    matrix=runs[i-1]/'prediction'
                    matrix.write_bytes(b'frozen')
                    seal=dict(heldout_gold_opened=False,files={'prediction':sha(matrix)},population=sha(protocol))
                if i==3:
                    seal.update({f'source_s{k}':v for k,v in enumerate(pins.values())},policy_code={})
                name=f'{i}.json'
                (reports/name).write_text(json.dumps(seal))
                pins[name]=sha(reports/name)
            preflight(root,runs,pins)
            matrix.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                preflight(root,runs,pins)
            matrix.write_bytes(b'frozen')
            seal['heldout_gold_opened']=True
            (reports/name).write_text(json.dumps(seal))
            pins[name]=sha(reports/name)
            with self.assertRaises(ValueError):
                preflight(root,runs,pins)

    def test_flip_and_trajectory(self):
        for size in (2,12):
            hits=np.ones((3,2,size),dtype=bool)
            hits[0,0,-1]=False
            self.assertEqual(all_correct(hits).sum(axis=1).tolist(),[1,2,2])

    def test_group_membership(self):
        public = {str(i):dict(source_group='g',subset='camera') for i in range(12)}
        gold = {str(i):dict(rotation_deg=i*30,flipped=bool(i%2)) for i in range(12)}
        group = [(i,str(i)) for i in range(12)]
        parts = {'3D/FlipEval':{'p':group[:2], 'orphan':group[2:3]},
                 'COMFORT/Trajectory12':{'t':group}}
        valid = dict(complete_units(parts, public, gold))
        self.assertEqual(valid, {'3D/FlipEval':group[:2], 'COMFORT/Trajectory12':group})
        gold['11']['rotation_deg']=0
        with self.assertRaises(AssertionError):
            list(complete_units(parts,public,gold))

    def test_aliases(self):
        aliases={'cc_body':'single_body','single_screen':'cc_screen'}
        reverse=protocol_members(aliases)
        self.assertEqual(reverse,{'single_body':['cc_body'],'cc_screen':['single_screen']})
        # Shared predictions still score separately against each protocol label.
        predicted={'single_body':0,'cc_screen':1}
        labels={'single_body':0,'cc_body':1,'cc_screen':1,'single_screen':1}
        hits={u:predicted[rep]==labels[u] for rep in predicted for u in [rep,*reverse[rep]]}
        self.assertTrue(hits['single_body'] and hits['single_screen'])
        self.assertFalse(hits['cc_body'] and hits['cc_screen'])
        with self.assertRaises(ValueError):
            protocol_members({'a':'b','b':'c'})

    def test_priority_and_boundary(self):
        self.assertEqual(error_bucket(['multi_instance_ambiguous','high_orient_entropy'],0,True),'entity')
        self.assertEqual(error_bucket([],0,True),'heading')
        self.assertEqual(error_bucket(['high_orient_entropy'],1,False),'heading')
        self.assertEqual(error_bucket([],0.4999,False),'boundary')
        self.assertEqual(error_bucket([],0.5,False),'residual')

    def test_cluster_bootstrap(self):
        # Within each group the paired effects cancel, including every seed.
        x=np.array([[1.],[-1.],[0.]])
        np.testing.assert_array_equal(ci_matrix(x,['a','a','b']),[[0.,0.]])
