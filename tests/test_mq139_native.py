"""Run python -B -m unittest discover -s tests -p 'test_mq139*.py' -v.

Synthetic cases exercise routing, rotations, native grading and provenance.
No real benchmark keys or files are needed.
"""
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from annotation.native_official import score
import mq139_native as api
from mq139_contract import potential, forbidden, unavailable
from mq139_inventory import basic, check_pair, fingerprint, opaque
from mq139_overlap import groups, edges, fields


PAIR = ["A.Left","B. Right"]
FOUR = ["A. Left front","B.Right front","C. Left hind","D.Right hind"]
Q = "Which leg is raised?"


def marks(*_):
    return dict(kind="original",order=-1,vote=0,xy=[[5,10],[40,10]],use={})


class Routing(unittest.TestCase):
    def test_four_choices_override_body_word(self):
        for arm in api.ARMS:
            it = api.prepare(Q,FOUR,arm,forbidden)
            self.assertEqual(it["kind"],"native")
            self.assertEqual(api.requests(it,0,"q4"),[dict(question=Q,options=FOUR)])
            self.assertEqual(api.requests(it,1,"iv")[0]["options"],
                             ["A.Right front","B. Left hind","C.Right hind","D. Left front"])

    def test_unsupported_stays_single_call(self):
        for text in ("Which arm?", "Which leg is on the LEFT?", "Which foot is raised",
                     "Which hand? Which one?", "Where is the foot?", "Which ear is higher?"):
            for arm in api.ARMS:
                it = api.prepare(text,PAIR,arm,forbidden)
                self.assertEqual(api.requests(it,1,"q8"),[dict(question=text,options=["A. Right","B.Left"])])

    def test_inverted_source_and_malformed_slots(self):
        self.assertEqual(api.scope(Q,["A. Right","B. Left"]),(None,"choices"))
        for choices in (["A. Left"],["B. Left","A. Right"],["A.Left","B."]):
            with self.assertRaises(ValueError):
                api.scope(Q,choices)

    def test_compact_options_and_potential(self):
        self.assertEqual(api.scope(Q,PAIR),("leg","eligible"))
        self.assertEqual(potential(Q,"leg"),"geometry")
        self.assertEqual(potential("Which foot is stepping forward?","foot"),"direction")
        self.assertEqual(potential("Which hand is raised?","hand"),"unchanged")
        self.assertEqual(potential("Which leg is raised?",None),"unchanged")

    def test_only_unavailable_tool_is_recoverable(self):
        it = api.prepare(Q,PAIR,"Full",unavailable)
        self.assertEqual((it["reason"],it["kind"]),("unavailable","native"))
        with self.assertRaises(AssertionError):
            api.prepare(Q,PAIR,"M",forbidden)
        self.assertEqual(api.finish(it,0,None),"")
        self.assertEqual(api.finish(it,0,"maybe"),"")
        self.assertEqual(api.finish(it,0," b "),"B")

    def test_real_dispatch_from_synthetic_ankles(self):
        points = np.zeros((133,3))
        points[13],points[15],points[16] = [20,30,.7],[20,40,.7],[80,80,.7]
        runner = api.observe(lambda:((100,100),points),forbidden,forbidden,forbidden)
        item = api.prepare(Q,PAIR,"Full",runner)
        self.assertEqual(item["kind"],"geometry")
        self.assertEqual(api.requests(item,0,"q8"),[])
        self.assertEqual([api.finish(item,s,None) for s in (0,1)],["A","B"])
        with self.assertRaises(ValueError):
            api.finish(item,0,[1,2])

    def test_dual_margins_rotate_both_orders(self):
        it = api.prepare(Q,PAIR,"D2",forbidden)
        for s in (0,1):
            inputs = api.requests(it,s,"q4")
            delta = [3. if "Right" in job["options"][1] else -4. for job in inputs]
            self.assertEqual(api.finish(it,s,api.align(it,s,delta)),"BA"[s])
        self.assertEqual(api.finish(it,0,[2,-2]),"")
        self.assertEqual(api.finish(it,0,None),"")
        with self.assertRaises(ValueError):
            api.align(it,0,[0,np.nan])

    def test_marker_assignment_and_no_metadata(self):
        for arm in ("L","X","Full","Max"):
            it = api.prepare(Q,PAIR,arm,marks)
            for model in ("iv","q4","q8"):
                jobs = api.requests(it,0,model)
                self.assertEqual([u["swap"] for u in jobs],[False,True])
                keys = {"question","xy","swap"}
                if model=="iv" and arm!="L":
                    keys.add("order")
                self.assertTrue(all(set(j)==keys for j in jobs))
                for s in (0,1):
                    self.assertEqual(api.finish(it,s,api.align(it,s,[3,-1])),"AB"[s])

    def test_both_anatomical_orders_and_both_marker_colors(self):
        for k in ("original","restored"):
            for order in (1,-1):
                item = api.prepare(Q,PAIR,"Full",lambda *_:dict(marks(),kind=k,order=order))
                for shift in (0,1):
                    for pos in (-1,1):
                        delta = [2*pos,-pos]
                        expected = ("BA" if pos==order else "AB")[shift]
                        self.assertEqual(api.finish(item,shift,api.align(item,shift,delta)),expected)

    def test_wrong_order_or_extra_decision_rejected(self):
        for update in (dict(order=0),dict(xy=[[5,3],[5,4]]),dict(uid="x"),dict(vote=1)):
            with self.assertRaises(ValueError):
                api.prepare(Q,PAIR,"M",lambda *_:dict(marks(),**update))

    def test_invalid_external_order(self):
        it = api.prepare(Q,PAIR,"D1",forbidden)
        for s in (True,-1,2):
            with self.assertRaises(ValueError):
                api.requests(it,s,"q4")


class Official(unittest.TestCase):
    rows = [dict(uid="alpha",key="one",options=PAIR),dict(uid="beta",key="two",options=FOUR)]
    targets = [dict(id="one",answer="A",n=2,family="human2"),
               dict(id="two",answer="D",n=4,family="animal4")]

    def examples(self):
        return [dict(uid=u,shift=j,prediction=v) for u,letters in (("beta","DCBA"),("alpha","AB"))
                for j,v in enumerate(letters)]

    def test_grade_rotations_by_question(self):
        x = self.examples()
        self.assertEqual(score(self.targets,api.submission(self.rows,x,True),True)["correct"],2)
        x[3]["prediction"] = ""
        out = score(self.targets,api.submission(self.rows,x,True),True)
        self.assertEqual((out["total"],out["correct"]),(2,1))
        single = api.submission(self.rows,x[::4],False)
        self.assertEqual(score(self.targets,single)["correct"],2)

    def test_missing_extra_unknown_or_invalid_letter(self):
        x = self.examples()
        for bad in (x[1:],x+x[:1],x[:-1]+[dict(x[-1],prediction="C")],
                    x[:-1]+[dict(x[-1],uid="one")],x[:-1]+[dict(x[-1],shift=True)]):
            with self.assertRaises(ValueError):
                api.submission(self.rows,bad,True)
        with self.assertRaises(ValueError):
            api.submission(self.rows,x,False)

    def test_duplicate_original_and_duplicate_public_key(self):
        for field in ("uid","key"):
            bad = [self.rows[0],dict(self.rows[1],**{field:self.rows[0][field]})]
            with self.assertRaises(ValueError):
                api.submission(bad,self.examples(),True)


class Provenance(unittest.TestCase):
    def test_bind_identity_and_original_bytes(self):
        h = "f"*64
        key = opaque("x.jpg")[:20]
        raw = dict(id=key,question=Q,options=PAIR,image="old/x.jpg")
        pub = dict(id=opaque("MirrorQA|dev|"+key),image="images/ff/"+h+".jpeg",benchmark="MirrorQA",
                   subset="dev",image_sha256=h,source_group="g",extra_images=[],question=Q,options=PAIR)
        meta = dict(image="x.jpg",legacy_split="val",sha256=h,family="human2",source_group="src")
        self.assertEqual(check_pair("dev",pub,raw,meta)["key"],key)
        for override in (dict(id="x"),dict(extra_images=["y"]),dict(subset="val"),dict(answer="A"),
                         dict(image="../x.jpg"),dict(options=["A. Left","B. Right"])):
            with self.assertRaises(ValueError):
                check_pair("dev",dict(pub,**override),raw,meta)

    def test_image_pixel_and_mirror_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"x.png"
            im = Image.fromarray(np.tile(np.arange(9,dtype=np.uint8)*20,(8,1)))
            im.save(p)
            fp = fingerprint(p,sha256(p.read_bytes()).hexdigest())
            self.assertEqual(fp["mirror"], basic(ImageOps.mirror(im)))
            self.assertEqual((fp["bits"],fp["basic"],fp["mirror"]),(2**64-1,0,2**64-1))
            with self.assertRaises(ValueError):
                fingerprint(p,"0"*64)

    def test_same_group_bridge_and_duplicate_keys(self):
        x = [dict(sha=k,source=s,word=w) for k,s,w in (("a",1,"u"),("b",1,"v"),("c",2,"v"),("d",3,"x"))]
        self.assertEqual(groups(x,[],["source"]),["a","a","c","d"])
        self.assertEqual(groups(x,[dict(a="d",b="c")],["source","word"]),["a"]*4)
        self.assertEqual(fields(x[:2],x[1:],["source"])["source"],dict(unique=1,first=2,second=1))

    def test_near_thresholds_and_asymmetric_mirror(self):
        a = dict(bits=0,basic=0,mirror=2**60-1,pixel="x")
        b = dict(bits=63,basic=31,mirror=63,pixel="y")
        self.assertEqual(edges(dict(a=a,b=b)),[])
        for override in (dict(bits=31),dict(basic=15),dict(mirror=15),dict(pixel="x")):
            self.assertEqual(len(edges(dict(a=a,b=dict(b,**override)))),1)


if __name__ == "__main__":
    unittest.main()
