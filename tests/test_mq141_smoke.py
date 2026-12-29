"""Synthetic MQ141 smoke checks. Run unittest discover -s tests -p 'test_mq141*.py'.

Exercise real request routing, mocked tool outcomes, fee checks, and complete
sealed model exports. No external dataset, model or GPU is needed.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq8_data import dump,digest
from mq77_inputs import load
import mq141_requests as req
from mq141_inputs import select,MODELS
from mq141_tools import dispatch,close
from mq141_capture import capture
from mq141_review import compare,live

PAIR=["A.Left","B. Right"]
FOUR=["A.Left front","B. Right front","C. Left hind","D.Right hind"]


def question(n=2):
    return dict(uid="opaque",key="external",question="Which leg is stepping forward?",
                options=PAIR if n==2 else FOUR,part="leg" if n==2 else None)


class Pose:
    def __init__(self):
        self.calls=[]
    def joints(self,im,boxes):
        self.calls.append(boxes)
        pts=np.zeros((133,3))
        pts[13:17]=[[20,30,.7],[80,40,.7],[20,50,.7],[80,60,.7]]
        return [pts.tolist()]


class SensorTest(unittest.TestCase):
    def test_two_stage_cache(self):
        cache={}
        tool=Pose()
        im=Image.new("RGB",(100,100))
        first,_,late=dispatch(question(),cache,tool,im)
        self.assertTrue(late)
        self.assertNotIn("Full",first)
        maps=np.tile(np.arange(100)[:,None],(2,1,100))
        items,bills,late=dispatch(question(),cache,depth=lambda:maps)
        self.assertFalse(late)
        self.assertEqual(tool.calls,[[[0,0,100,100]]])
        self.assertEqual(items["Full"]["kind"],"depth")
        self.assertEqual(bills["Full"],dict(depth_pairs=1,frame=1))
        self.assertEqual(bills["L"],dict(frame=1))
        self.assertNotIn("uid",items["Full"])

    def test_local_failure_cached_and_charged(self):
        with patch.object(Pose,"joints",side_effect=req.api.ObservationUnavailable) as call:
            cache={}
            x,bills,late=dispatch(question(),cache,Pose(),Image.new("RGB",(90,90)))
            self.assertFalse(late)
            self.assertEqual(call.call_count,1)
            self.assertTrue(cache["frame"]["failed"])
            self.assertEqual(x["M"]["kind"],"native")
            self.assertEqual(bills["M"],dict(frame=1,failed=1))
            self.assertEqual(bills["D1"],{})

    def test_system_failure(self):
        with patch.object(Pose,"joints",side_effect=RuntimeError("backend")):
            with self.assertRaises(RuntimeError):
                dispatch(question(),{},Pose(),Image.new("RGB",(90,90)))

    def test_missing_cache(self):
        with self.assertRaisesRegex(ValueError,"uncaptured"):
            dispatch(question(),{})
        self.assertEqual(tuple(req.decisions(question())),("D1","D2"))

    def test_prioritized_quota(self):
        rows=[dict(question(4),uid=str(i),block="pending") for i in range(4)]
        queue={r["uid"]:dict(shifts=4,need_pose=False,category="animal4") for r in rows}
        self.assertEqual([t["ordinal"] for t in select(rows,queue,{})],[0,1])


class CaptureTest(unittest.TestCase):
    def setUp(self):
        self.im=Image.new("RGB",(100,100))

    def test_shared_direct_and_color_inputs(self):
        r=question()
        def observe(*args):
            return dict(kind="original",order=1,vote=0,xy=[[20,20],[80,80]],use={})
        items=req.decisions(r,observe)
        for m,n in (("iv",6),("q4",4)):
            jobs=req.jobs(r,items,m,self.im)
            self.assertEqual(len(jobs["unique"]),n)
            self.assertEqual(len(set(q["view"] for q in jobs["unique"].values())),3)
            for q in jobs["unique"].values():
                self.assertNotIn(r["uid"],str(q))
                self.assertNotIn(r["key"],str(q))

    def test_duplicate_packet_denied(self):
        r=question(4)
        items=req.decisions(r)
        jobs=req.jobs(r,items,"iv",self.im)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            req.decode(items,jobs,{},"iv")

    def test_drift(self):
        stats=Counter()
        old=dict(scores=[1]*10,tokens=10,tiles=1)
        new=dict(scores=[1.5]*12,tokens=11,tiles=1)
        compare(dict(decoded={"M":dict(answers=["A","B"])}),dict(a=old,b=old),
                dict(b=new,c=new),dict(M=dict(answers=["","B"])),stats)
        self.assertEqual(stats,Counter(max_abs=.5,matched=1,cost_drift=1,missing_old=1,
                         without_old=1,compared_slots=2,changed_slots=1))

    def test_missing_columns(self):
        r=question(4)
        def bad(*args):
            return [[1]*10]*4,[5]*4,dict(calls=1,padded=20)
        with patch.object(req,"image",return_value=self.im),self.assertRaisesRegex(ValueError,"capture"):
            capture(r,req.decisions(r),None,"iv",bad)

    def test_four_choice_exports(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(req,"image",return_value=self.im):
            root=Path(tmp)
            rows=[dict(question(4),uid=str(i),key="native"+str(i)) for i in range(2)]
            dump(root/"reference.json",{r["uid"]:dict(models={m:dict(packets={}) for m in MODELS}) for r in rows})
            (root/"pose").mkdir()
            close(root/"pose",dict(sample="demo"))
            obs=root/"observed"
            obs.mkdir()
            with (obs/"data.jsonl").open("x") as f:
                for r in rows:
                    items,bills,_=dispatch(r,{})
                    print(json.dumps(dict(uid=r["uid"],items=items,bills=bills)),file=f)
            close(obs,dict(sample="demo",pose=digest(root/"pose/seal.json")))
            def once(pics,items):
                self.assertEqual((len(pics),len(items)),(1,4))
                return [[0]*10+[2,1]]*4,[10]*4,dict(padded=40,calls=1,encoded_views=1,tiles=1)
            for m in MODELS:
                path=root/m
                path.mkdir()
                dump(path/"config.json",dict(key=m,ids=[34,35],revision=m))
                with (path/"raw.jsonl").open("x") as f:
                    for r in rows:
                        print(json.dumps(capture(r,req.decisions(r),None,m,once)),file=f)
                close(path,dict(sample="demo",observed=digest(obs/"seal.json")))
            with patch("mq141_review.read_checks",return_value={m:dict(revision=m) for m in MODELS}):
                live(rows,root,"demo",root/"review",None,root,root)
            for m in MODELS:
                data=load(root/"review"/(m+".json"))
                for v in data["submissions"].values():
                    self.assertEqual(len(v["original"]),2)
                    self.assertEqual([x["prediction"] for x in v["circular"]],["C"]*8)
                    self.assertEqual(v["original"][0]["id"],"native0")


if __name__=="__main__":
    unittest.main()
