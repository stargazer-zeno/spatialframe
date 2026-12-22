"""Test group contrasts and ordered-choice audit with synthetic data.

Run unittest discovery under src:scripts. Include two- and four-choice
sequences, one-sided answers, changed wrong answers and incomplete batches.
"""
from collections import Counter
import unittest

from v4_s3g_specialist import rotations, summarize, batch_cost


class Rotations(unittest.TestCase):
    def test_cases(self):
        for seq, result in [([0,0],'correct'),([1,1,1,1],'stable_wrong'),
                            ([0,1],'changed'),([2,1,2,1],'changed'),
                            ([2,1,-1,0],'invalid'),([-1,-1],'invalid')]:
            self.assertEqual(rotations(seq,0),result)
        with self.assertRaises(ValueError):
            rotations([],0)

    def test_batch_partial_final(self):
        rows = [dict(batch_start=s,batch_seconds=t) for s,t in [(0,4),(0,4),(0,4),(3,2)]]
        self.assertEqual(batch_cost(rows,3)['total'],6.)
        rows[2]['batch_seconds']=7
        with self.assertRaises(ValueError):
            batch_cost(rows,3)
        with self.assertRaises(ValueError):
            batch_cost([dict(batch_start=1,batch_seconds=1)],3)

    def test_net_shared_coverage(self):
        ids=list('abcdefg')
        index={i:dict(group=k//2) for k,i in enumerate(ids)}
        direct=dict(zip(ids,[[0,0],[1,1],[-1,0],[0,1],[0,1],[1,1],[-1,-1]],strict=True))
        geom=dict(zip(ids,[0,0,0,-1,1,0,-1],strict=True))
        result=summarize(ids,index,geom,direct,dict.fromkeys(ids,0))
        self.assertEqual(result['groups'],4)
        self.assertEqual(result['geometry_correct'],4)
        self.assertEqual(result['direct']['correct'],3)
        self.assertEqual(result['direct']['circular_correct'],1)
        self.assertEqual(result['geometry_minus_direct']['common'],4)
        self.assertEqual(result['net_correct'],dict(shared=1,coverage=0))
        self.assertEqual(result['rotation_patterns'],Counter(correct=1,stable_wrong=2,changed=2,invalid=2))

    def test_empty_intersection(self):
        r=summarize(['a','b'],{'a':dict(group=0),'b':dict(group=1)},
                    {'a':0,'b':-1},{'a':[-1,1],'b':[0,0]},{'a':0,'b':1})
        self.assertIsNone(r['geometry_minus_direct']['common_delta'])
        self.assertEqual(r['net_correct'],dict(shared=0,coverage=1))


class Ceiling(unittest.TestCase):
    def test_known_errors_cannot_be_repaired_by_parsing(self):
        from v4_s3g_bounds import cases
        self.assertEqual(cases([0,1,-1,0],0),((1,1,0,0),'valid_error'))
        self.assertEqual(cases([0,-1],0),((1,1,0,1),'invalid_only'))
        self.assertEqual(cases([-1,1],0),((0,1,0,0),None))
        self.assertEqual(cases([-1,-1],0),((0,1,0,1),None))
        self.assertEqual(cases([1,1],0),((0,0,0,0),None))

    def test_ceiling_is_attainable_for_all_two_turn_cases(self):
        from itertools import product
        from v4_s3g_bounds import cases
        for seq in product([-1,0,1],repeat=2):
            completions = [a for a in product([0,1],repeat=2)
                           if all(x<0 or x==y for x,y in zip(seq,a))]
            for target in (0,1):
                row, _ = cases(seq,target)
                self.assertEqual(row[1],max(int(a[0]==target) for a in completions))
                self.assertEqual(row[3],max(int(a==(target,target)) for a in completions))

    def test_target_alignment_does_not_assume_native_A(self):
        from v4_s3g_bounds import positions
        orders=[[0,1],[1,0]]
        self.assertEqual(positions([1,1],1,orders),[0,1])
        self.assertEqual(positions([0,1],1,orders),[0,0])
        self.assertEqual(positions([-1,1],1,orders),[0,-1])
        with self.assertRaises(ValueError):
            positions([1,1],1,[[0,1],[0,1]])
        perms=[[0,1,2,3],[3,0,1,2],[2,3,0,1],[1,2,3,0]]
        self.assertEqual(positions([2,2,2,2],2,perms),[0,1,2,3])

    def test_conditional_and_full_position_scores(self):
        from v4_s3g_bounds import by_letter
        ids=['a','b','c']
        index={i:dict(group=i) for i in ids}
        orders={i:[[0,1],[1,0]] for i in ids}
        rows={'a':[0,[0,1]],'b':[0,[1,1]],'c':[0,[-1,1]]}
        result=by_letter(ids,index,rows,dict.fromkeys(ids,1),1,orders)['2']
        self.assertEqual(result['correct_by_target'],[3,1])
        self.assertEqual(result['always_same_letter'],[1,0])
        self.assertEqual(result['invalid_by_target'],[0,1])
        self.assertEqual(result['both_valid_A_minus_B']['wins'],1)
