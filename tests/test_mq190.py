"""Exercise identity conflict strata, routing, invalid input and camera-pair denominators."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq190_capture import select
from mq190_stats import (assignment, membership, groups, partition, comparison,
                         compact, geometry, person_summary)
from mq190_measure import SIZES
from mq190_lock import sensors, check, PILOT, same
from mq190_audit import locate, recount, label


def person(x,w,score):
    return dict(box=[x,950,x+w,1150],score=score,label="person")


def example():
    r = select([person(500,200,.8),person(1900,80,.6),person(3000,400,.7)])
    r["joints"] = [np.tile([x,1000.,.8],(133,1)).tolist() for x in (10,600,3200,1940)]
    return r,np.tile([1940,1000],(8,1))


class Select(unittest.TestCase):
    def test_shared_order_and_center(self):
        r,ref = example()
        same([r["choices"][k][0] for k in ("frame","largest","first","central")],[0,2,1,3])
        self.assertEqual(locate(r,ref),[None,False,False,True])

    def test_tie_in_order_and_geometric_rejection(self):
        r = select([person(1930,50,.7),person(1860,50,.7)])
        self.assertEqual(r["choices"]["first"],[1,"ordered_tie"])
        self.assertEqual(r["boxes"][1][0],1860)
        for k in ("largest","central"):
            self.assertEqual(r["choices"][k],[None,"tie"])

    def test_threshold_and_duplicates(self):
        r = select([person(10,200,.25),person(1200,400,.9),person(1201,400,.55)])
        self.assertEqual(r["kept_scores"],[.9])
        self.assertEqual(r["info"]["people"],1)

    def test_no_choice_and_overflow(self):
        for raw in ([],[person(300*i,100,.8) for i in range(9)]):
            r = select(raw)
            for k in ("first","largest","central"):
                self.assertIsNone(r["choices"][k][0])

    def test_ambiguous_shared_hip(self):
        r,ref = example()
        r["boxes"][2] = [1850,900,2100,1200]
        m = assignment(r,ref)
        self.assertEqual(m["covers"],[2,3])
        self.assertEqual(membership(m,3),0)

    def test_missing_candidates(self):
        r,ref = example()
        for pose in r["joints"]:
            pose[12][2] = .1
        m = assignment(r,ref)
        self.assertFalse(m["best"])
        self.assertIsNone(m["consensus"])

    def test_proxies_disagree(self):
        r,ref = example()
        r["joints"][1],r["joints"][3] = r["joints"][3],r["joints"][1]
        m = assignment(r,ref)
        self.assertTrue(m["disagree"])
        self.assertIsNone(m["consensus"])

    def test_full_image_has_no_assigned_identity(self):
        r,ref = example()
        m = assignment(r,ref)
        masks = partition([r,r],[m,m],"frame")
        self.assertTrue(masks["uncertain"][0])
        self.assertFalse(masks["hip_only"][0])
        self.assertEqual(membership(m,None),0)

    def test_conflict_takes_precedence(self):
        parts = groups([1,1,0,-1,1,0,-1,1])
        same(parts["aligned"],[1,0,0,0])
        same(parts["conflict"],[0,1,0,1])
        same(parts["uncertain"],[0,0,1,0])
        self.assertEqual(label([None,False]),"conflict")


class Order(unittest.TestCase):
    def test_pair_effects_and_empty(self):
        p = np.ones((6,9),int)
        y = p.copy()
        p[0,0],p[2,2],p[4,0],p[4,2] = -1,0,0,0
        r = comparison(p,y,np.ones(3,bool))
        self.assertEqual((r["gain"],r["loss"]),(1,1))
        self.assertEqual(compact(r),recount(range(3),p,y)[0])
        self.assertEqual(compact(comparison(p,y,np.zeros(3,bool))),[0]*9)

    def test_empty_measurements(self):
        m = np.zeros(2,bool)
        a = dict(uv=np.ones((4,4,8,2)),joint_ok=np.zeros((4,4,8),bool),
                 stable=np.zeros((4,4,2,4)),bounds=np.zeros((4,4,2,4,4)))
        b = np.ones((4,2))
        v = geometry(a,1,a["uv"][0],b,b,m)
        self.assertEqual(v["legs"],0)
        self.assertIsNone(v["median_iou"])

    def test_people(self):
        r,ref = example()
        a = dict(joint_ok=np.ones((4,1,8),bool),good=np.ones((4,1),bool))
        s = person_summary([r],[assignment(r,ref)],a,np.ones(1,bool))
        self.assertEqual(s["overlap"]["first_central"],[0,1])
        self.assertEqual(s["policy"]["central"]["aligned"],1)

    def test_prevent_fold_swap(self):
        clip = np.repeat(PILOT,SIZES)
        a = dict(clip=clip,x=np.zeros((4,136,16)),good=np.zeros((4,136),bool),
                 stable=np.zeros((4,136,2,4)))
        _,ok,s,_,f = sensors(a)
        same(np.bincount(f),[120,16])
        p = np.zeros((*ok.shape,9),int)
        check(p,ok,s)
        p[1,0,0,1] = 1
        with self.assertRaises(AssertionError):
            check(p,ok,s)
        a["clip"] = clip[::-1]
        with self.assertRaises(AssertionError):
            sensors(a)
