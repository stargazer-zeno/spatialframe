"""Check the frozen 22 features, missing-view behavior, and paired joint-study evaluation.

Run with unittest discovery. Fixtures reorder public option identities, exercise equality
ties and verify that old 15 features and exact fallback decisions are retained.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import native_joint_evidence as joint
import report_native_joint_evidence as report
from native_chain_scores import SEEDS


def scores(options):
    # Each list is in ORIGINAL semantic order, then rotated as for a physical model call.
    aligned=[[0,0,0,0],[1,0,0,0],[1,0,0,0],[0,1,0,0]]
    return [dict(shift=i,original_slot=[(j+i)%4 for j in range(4)],
                 direct=np.roll(row,-i).tolist(),marked=np.roll(row,-i).tolist()) for i,row in enumerate(aligned)]


class Features(unittest.TestCase):
    def setUp(self):
        options=["A. Right hind","B. Left fore","C. Left posterior","D. Right front"]
        self.item=dict(id="k",category="animal",options=options,observation="image")
        self.old=dict(id="k",n=4,options=options,base_logits=[0.,1.,-.1,0.],features=np.zeros((4,15)).tolist(),
                      request=False,available=False,agent=1)

    def test_public_matched_identity_and_15_original_fields(self):
        pub=dict(unique_match_option=0,target_box=[1,2,3,4])
        new=joint.enhance(self.item,self.old,scores(self.item["options"]),pub)
        self.assertEqual((new["agent"],new["old_agent"]),(0,1))
        arr=np.array(new["features"])
        np.testing.assert_array_equal(arr[:,:15],self.old["features"])
        np.testing.assert_array_equal(arr[:,15:18],[[1,1,1],[0,0,0],[0,1,0],[1,0,0]])
        self.assertTrue(new["request"] and new["available"] and new["extra_target_request"] and new["pose_request"])
        self.assertEqual(new["base_logits"],[2.1,1,-.1,0])

    def test_aggregate_vote_splits_ties_and_aligned_population_sd(self):
        ordered=scores(self.item["options"])
        got=joint.order_features(ordered,"direct")
        np.testing.assert_array_equal(got[:,0],np.array([2.25,1.25,.25,.25])/4)
        probs=np.exp([1,0,0,0]);probs/=probs.sum()
        expected=np.array([[.25]*4,probs,probs,np.roll(probs,1)])
        np.testing.assert_allclose(got[:,1],expected.std(0))
        changed=[dict(x) for x in ordered];changed[-1]["original_slot"]=changed[0]["original_slot"]
        with self.assertRaises(ValueError): joint.order_features(changed,"direct")

    def test_unrequested_view_and_unavailable_are_both_zero(self):
        for item,public in [(dict(self.item,category="human"),None),(dict(self.item,observation=None),dict(unique_match_option=None,target_box=None))]:
            values=scores(item["options"])
            for x in values: del x["marked"]
            r=joint.enhance(item,self.old,values,public)
            self.assertEqual(r["agent"],self.old["agent"])
            self.assertFalse(r["matched"] or r["available"] or r["pose_request"])
            np.testing.assert_array_equal(np.array(r["features"])[:,15:18],np.zeros((4,3)))
            np.testing.assert_array_equal(np.array(r["features"])[:,20:22],np.zeros((4,2)))


class Grading(unittest.TestCase):
    def test_repeated_sources_and_irreducible_fallback(self):
        rows=[];gold={}
        for i in range(12):
            k=str(i);f=i<6
            p=dict(id=k,n=4,source_group=str(i%6))
            p.update({m:1 for m in report.ARMS})
            p.update({flag:False for flag in report.COUNTERS})
            p.update(matched=f,agent=0 if f else 1,RL=0,CE=0)
            rows.append(p);gold[k]=dict(family="animal4",n=4,answer="A")
        result=report.aggregate([list(rows) for _ in SEEDS],gold)
        self.assertEqual(result["n"],12);self.assertEqual(result["sources"],6)
        self.assertEqual(result["mean_paired"]["all"]["agent-old_agent"]["delta_questions"],6)
        self.assertEqual(result["mean_paired"]["fallback"]["agent-old_agent"]["ci95_pp"],[0.,0.])
        self.assertEqual(result["mean_paired"]["all"]["RL-CE"]["ci95_pp"],[0.,0.])
        self.assertFalse(result["rl_above_supervision"])
