"""Synthetic tests for MQ140. Run unittest discover -s tests -p 'test_mq140*.py'.

Exercise structured requests, token readout, costs, abstentions and recounts.
No external model or MirrorQA archive is required.
"""
import sys
from pathlib import Path
import unittest
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq91_views import texts
import mq139_native as api
import mq140_runtime as rt
from mq140_audit import diagnose,inspect
from mq140_replay import exports

STEP="Which leg is stepping forward?"
PAIR=["A. Left","B. Right"]
FOUR=["A. Left front","B.Right front","C.Left hind","D. Right hind"]


def unexpected(*args):
    raise AssertionError("unexpected callback")


def miss(*args):
    raise api.ObservationUnavailable


def pose(pair=False):
    p=np.zeros((133,3))
    if pair:
        p[13:17]=[[20,30,.7],[80,40,.7],[20,50,.7],[80,60,.7]]
    return (100,100),p.tolist()


def person(req):
    return dict(person=[dict(box=[0,0,46,90],score=.8,label="person")])


class Measures(unittest.TestCase):
    def test_failed_tools(self):
        for f,d,t,c,bill in (
            (miss,unexpected,unexpected,unexpected,{}),
            (lambda:pose(True),miss,unexpected,unexpected,dict(depth_pairs=1)),
            (pose,unexpected,miss,unexpected,dict(detection=1,categories=1)),
            (pose,unexpected,person,miss,dict(detection=1,categories=1,crop=1))):
            it,pay=rt.measure(STEP,PAIR,"Full",f,d,t,c)
            self.assertEqual((it["kind"],pay),("native",dict(frame=1,failed=1,**bill)))
            self.assertEqual(len(api.requests(it,0,"iv")),1)

    def test_system_error(self):
        with self.assertRaises(AssertionError):
            rt.measure(STEP,PAIR,"Full",*([unexpected]*4))

    def test_free_vote(self):
        maps=np.tile(np.arange(100)[:,None],(2,1,100))
        it,pay=rt.measure(STEP,PAIR,"Full",lambda:pose(True),lambda:maps,unexpected,unexpected)
        self.assertEqual(pay,dict(frame=1,depth_pairs=1))
        letters,bills=rt.execute(it,"q4",unexpected)
        self.assertEqual((letters,bills),(["B","A"],[{},{}]))

    def test_unsupported(self):
        for k in api.ARMS:
            it,pay=rt.measure("Which leg is on the LEFT?",PAIR,k,*([unexpected]*4))
            self.assertEqual((it["kind"],pay),("native",{}))


class Readout(unittest.TestCase):
    def test_slots(self):
        for arm in api.ARMS:
            it=api.prepare(STEP,FOUR,arm,unexpected)
            z=[0.,0.]+[1000.]*8+[1.,2.]
            def answer(spec):
                self.assertEqual(spec["n"],4)
                self.assertEqual(set(spec),{"text","n","xy","swap"})
                return z,23,1
            values,fee=rt.execute(it,"iv",answer)
            self.assertEqual(values,["D"]*4)
            self.assertEqual(fee,[dict(inputs=1,unique=1,tokens=23,tiles=1)]*4)
            z[10]=3.
            self.assertEqual(rt.decode(it,0,[z]),"C")
            z[10]=2.+1.e-13
            self.assertEqual(rt.decode(it,0,[z]),"")
            with self.assertRaisesRegex(ValueError,"missing C"):
                rt.decode(it,0,[z[:10]])

    def test_direct_swap_and_cache(self):
        item=api.prepare(STEP,PAIR,"D2",unexpected)
        def respond(spec):
            return [0,3 if "A. Left" in spec["text"] else 1]+[20]*10,15,0
        a,b=rt.execute(item,"q8",respond)
        self.assertEqual(a,["B","A"])
        self.assertEqual([x["unique"] for x in b],[2,0])
        self.assertEqual([x["tokens"] for x in b],[30,30])
        self.assertEqual(rt.execute(api.prepare(STEP,PAIR,"D1",unexpected),"q8",respond)[0],["B","B"])

    def test_response_missing(self):
        it=api.prepare(STEP,PAIR,"D2",unexpected)
        v,b=rt.execute(it,"iv",miss)
        self.assertEqual((v,[x["failed"] for x in b]),(["",""],[2,0]))
        with self.assertRaises(AssertionError):
            rt.execute(it,"iv",unexpected)
        with self.assertRaises(ValueError):
            rt.execute(it,"iv",lambda spec:([0]*10,0,1))

    def test_bad_channels(self):
        item=api.prepare(STEP,PAIR,"D1",unexpected)
        for packets in ([],[[0]*9],[[1]*11],[[float("nan")]*10],[[0]*10]*2):
            with self.assertRaises(ValueError):
                rt.decode(item,0,packets)
        self.assertEqual(rt.decode(item,0,[[1]*10]),"")

    def test_ring_identity(self):
        rgb=Image.new("RGB",(100,100))
        for part in api.PARTS:
            q="Which "+part+" is raised?"
            for h in (1,-1):
                def mark(*args):
                    return dict(kind="original",order=h,vote=0,xy=[[20,25],[70,30]],use={})
                it=api.prepare(q,PAIR,"Full",mark)
                specs=api.requests(it,0,"iv")
                for s,job in enumerate(specs):
                    visible=rt.visible(job,part)
                    base=rt.visible(api.requests(it,0,"q4")[s],part)
                    self.assertEqual(visible["text"],texts(base["text"],part,h,"x",s)["E"])
                    self.assertNotEqual(rgb.tobytes(),rt.render(rgb,visible).tobytes())
                def logits(spec):
                    # Only lower-case colors differ. The first request favors blue.
                    z=[1000]*6+[0,4*spec["swap"],0,4*(1-spec["swap"]),999,999]
                    return z,41,2
                v,b=rt.execute(it,"iv",logits)
                self.assertEqual(v,["B","A"] if h==1 else ["A","B"])
                self.assertEqual([x["unique"] for x in b],[2,0])

    def test_metadata_excluded(self):
        with self.assertRaises(ValueError):
            rt.visible(dict(question=STEP,options=PAIR,uid="row"),"leg")
        with self.assertRaises(ValueError):
            rt.visible(dict(question=STEP,swap=False,xy=[],label=0),"leg")


class Recount(unittest.TestCase):
    def test_wrong_and_missing(self):
        z=np.array([[[1,-1]],[[0,-1]],[[-1,-1]]])
        stats=diagnose(z,np.ones(3),dict(Full=np.array([[-1],[1],[1]])))
        self.assertEqual(stats["repeat_B"],[1])
        self.assertEqual(stats["against_either"]["Full"],dict(added=[2],from_two_wrong=[1],
                         from_miss=[1],lost=[1],net=[1]))

    def test_export_integrity(self):
        rows=[dict(uid="x",key="y",options=PAIR,block="common")]
        x=dict(uid=["x"],fees=np.zeros((1,7,1,2,4),int),tools=np.zeros((1,7,5),int),
               answers=np.ones((1,7,1,2),int),routes=np.full((1,7),"native"))
        _,book=exports(rows,["q8"],x)
        self.assertEqual(inspect(rows,["q8"],x,book),dict(original=7,circular=14))
        book["M_q8"]["circular"][1]["shift"]=0
        with self.assertRaises(ValueError):
            inspect(rows,["q8"],x,book)


if __name__=="__main__":
    unittest.main()
