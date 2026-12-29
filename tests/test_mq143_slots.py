"""Exercise MQ143 with synthetic transport, geometry and failure fixtures.

Run python -B -m unittest discover -s tests -p 'test_mq143*.py' -v.
No weights, public assets or network are needed.
"""
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq143_frames as frames
import mq143_shuffle as shuffle
import mq143_slots as slots
from mq143_review import probe

QUESTION="Which hand is the man holding a cup with?"
CHOICES=frames.SLOTS
COMPASS=list(frames.DIRECTIONS[:4])
IMAGE=Image.new("RGB",(130,100),"black")


def hands(im):
    pts=np.zeros((133,3))
    pts[9:11]=[[30,40,.95],[100,42,.96]]
    return pts.tolist()


def raw(a=1,b=0,c=0,d=0):
    return [a,b]+[100]*8+[c,d]


def backend(answers,version="q8",inspect=None):
    def call(views,jobs):
        if inspect:
            inspect(views,jobs)
        return answers,[30]*len(jobs),dict(calls=1,padded=30*len(jobs))
    return call,dict(revision=slots.REVISIONS[version],ids=slots.columns(version))


class SlotsTest(unittest.TestCase):
    def test_legend_and_swap(self):
        def check(views,jobs):
            self.assertEqual(list(views),[0,1])
            for i,j in enumerate(jobs):
                self.assertEqual(set(j),{"spec","view"})
                self.assertEqual(set(j["spec"]),{"text"})
                lines=j["spec"]["text"].splitlines()
                self.assertEqual(lines[1:], [QUESTION,"A. left","B. right","C. can not determine",
                                             "D. can not determine","Answer with the option letter only."])
                self.assertIn("Red marks the person's "+("left","right")[i],lines[0])
                self.assertEqual(j["view"],i)
            self.assertNotEqual(views[0].tobytes(),views[1].tobytes())
            self.assertEqual(views[0].getpixel((30,35)),(255,24,24))
            self.assertEqual(views[1].getpixel((30,35)),(24,64,255))
        result=slots.run(IMAGE,QUESTION,CHOICES,"q8","mapped",
                         backend([raw(c=4),raw(d=6)],inspect=check),hands)
        self.assertEqual((result["letter"],result["state"],result["route"]),("D","unknown","mapped"))
        self.assertEqual(result["logits"],[1,0,2,3])
        self.assertEqual(result["bill"]["requests"],2)

    def test_crossed_hands_control(self):
        def crossed(im):
            pts=hands(im)
            pts[9],pts[10]=pts[10],pts[9]
            return pts
        args=(IMAGE,QUESTION,CHOICES,"q4")
        provider=backend([raw(),raw(b=2)],"q4")
        named=slots.run(*args,"mapped",provider,crossed)
        anon=slots.run(*args,"anonymous",provider,crossed)
        self.assertEqual(anon["state"],"tie")
        self.assertEqual(anon["views"],named["views"])
        self.assertIn("Red marks the person's right",named["requests"][0]["text"])
        self.assertTrue(all(r["text"].startswith(QUESTION) for r in anon["requests"]))
        self.assertEqual(anon["bill"],named["bill"])

    def test_direct_and_direction(self):
        def forbidden(im):
            self.fail("unbudgeted pose")
        for arm in slots.ARMS:
            out=slots.run(IMAGE,"Which direction?",COMPASS,"iv",arm,backend([raw(c=2)],"iv"),forbidden)
            self.assertEqual((out["letter"],out["state"],out["bill"]["frame"]),("C","selected",0))
        out=slots.run(IMAGE,QUESTION,CHOICES,"iv","native",backend([raw(c=2)],"iv"),forbidden)
        self.assertEqual(out["state"],"unknown")

    def test_failed_sensor(self):
        def unavailable(im):
            raise slots.req.api.ObservationUnavailable
        for fn,reason in ((unavailable,"unavailable"),(lambda im:np.zeros((133,3)),"no_pair")):
            r=slots.run(IMAGE,QUESTION,CHOICES,"q8","mapped",backend([raw()]),fn)
            self.assertEqual((r["route"],r["letter"]),(reason,"A"))
            self.assertEqual(r["bill"],dict(requests=1,frame=1,frame_failed=int(fn==unavailable),failed=0))

    def test_missing_and_partial(self):
        def unavailable(views,jobs):
            raise slots.req.api.ObservationUnavailable
        call,cfg=backend([None,raw()])
        for provider,n in ((call,1),(unavailable,2)):
            out=slots.run(IMAGE,QUESTION,CHOICES,"q8","mapped",(provider,cfg),hands)
            self.assertEqual((out["letter"],out["state"],out["bill"]["failed"]),("","unavailable",n))
            self.assertEqual(out["bill"]["requests"],2)

    def test_columns(self):
        for bad in ([raw()[:10]],[raw(c=float("nan"))],[raw(c=True)],[],[raw(),raw()]):
            with self.assertRaises(ValueError):
                slots.run(IMAGE,QUESTION,CHOICES,"q8","native",backend(bad))
        fn,cfg=backend([raw()])
        cfg["ids"][-2:]=[35,34]
        with self.assertRaises(ValueError):
            slots.run(IMAGE,QUESTION,CHOICES,"q8","native",(fn,cfg))
        with self.assertRaises(ValueError):
            slots.run(IMAGE,QUESTION,CHOICES,"q4","native",backend([raw()]))

    def test_transport(self):
        rows=[dict(uid=i,key=[k,"1_2"],question=QUESTION,options=CHOICES)
              for i,k in enumerate(("t1","t2"))]
        self.assertEqual(probe(rows),dict(selected=4,unknown=4,tie=4,unavailable=2))
        x=dict(uid=0,shift=0,prediction="D")
        for malformed in ([x],[x,x],[x,dict(x,uid=1,shift=1)],[x,dict(x,uid=1,prediction="unknown")]):
            with self.assertRaises(ValueError):
                slots.submit(rows,malformed)
        with self.assertRaises(ValueError):
            slots.prepare(QUESTION,CHOICES[:2])
        with self.assertRaises(ValueError):
            slots.prepare(QUESTION,["right","left",*CHOICES[2:]])

    def test_mixed_binding(self):
        rows=[dict(uid=i,key=[k,"1_2"],question=QUESTION,options=CHOICES)
              for i,k in enumerate(("first","second","third","fourth"))]
        answers=["A","","D","C"]
        data=[dict(uid=i,shift=0,prediction=answers[i]) for i in (2,0,3,1)]
        result=slots.submit(rows,data)
        self.assertEqual({(x["task_type"],x["id"]):x["prediction"] for x in result},
                         {tuple(x["key"]):answers[x["uid"]] for x in rows})


class DirectionTest(unittest.TestCase):
    def test_exhaustive(self):
        rows=list(combinations(frames.DIRECTIONS,4))
        table=shuffle.grid(rows,rows)
        counts=np.zeros(16,int)
        for i,x in enumerate(rows):
            for j,y in enumerate(rows):
                expected=frames.transforms([(x,y)])["disjoint"]
                self.assertEqual(table[i,j].tolist(),[bool(expected[t]) for t in shuffle.STEPS])
                counts+=table[i,j]
        self.assertEqual(counts.tolist(),[70]*16)

    def test_blocks(self):
        labels=np.array(["a","b","a","c","b"])
        flags=np.tile((labels[:,None]!=labels[None,:])[:,:,None],(1,1,16))
        r=shuffle.randomize(flags,labels,np.random.default_rng(42),1149)
        self.assertEqual((r["feasible_count"],r["movable"]),({16:1149},4))
        self.assertGreater(r["mean_moved"],0)

    def test_referent(self):
        def inspect(subject):
            return frames.parse(QUESTION,
                f"Taking the camera lens as the front, what direction is the {subject} looking toward?",
                f"Imagine you're the {subject} in this image — which direction are you facing?")
        r=inspect("man")
        self.assertEqual(r["verbs"],"looking_facing")
        self.assertTrue(r["explicit_camera"] and r["compatible"] and not r["explicit_ego"])
        self.assertEqual(inspect("woman")["reason"],"different_head")
        self.assertEqual(inspect("elephant")["reason"],"nonhuman_direction")
        self.assertEqual(inspect("man in red")["reason"],"modifier_unmatched")
        with self.assertRaises(ValueError):
            frames.parse(QUESTION,"Direction?","Direction?")

    def test_transitive(self):
        ids,r=frames.components([["X","Y"],["Z"],["Z","Y"],["T"]])
        self.assertEqual((r["groups"],r["largest"]),(2,3))
        self.assertEqual(ids[:3],[ids[0]]*3)
        self.assertNotEqual(ids[0],ids[-1])


if __name__=="__main__":
    unittest.main()
