"""Run unittest discover -s tests -p 'test_mq142*.py' for source-screen fixtures.

All records and ZIP bytes here are synthetic. No network, real prompts or
external archives are required.
"""
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
import zipfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq142_range import Window,manifest,MB
from mq142_manifest import extract,project
from mq142_scope import screen,ego,EGO_REV
from mq142_cross import check_pair
from mq142_verify import recount,bundles
from mq142_pairing import audit

OPTIONS=["left","right","can not determine","can not determine"]


class ArchiveTest(unittest.TestCase):
    def test_projection(self):
        data=[dict(id="1_0",question="Which hand?",options=OPTIONS,answer=0,reason="unknown",extra=3)]
        raw=project(json.dumps(data))
        self.assertEqual(set(raw[0]),{"id","question","options"})
        self.assertEqual(raw[0]["options"],OPTIONS)

    def test_name_and_integrity(self):
        buf=BytesIO()
        with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
            z.writestr("small.json",b"data")
        with zipfile.ZipFile(buf) as z:
            entry=manifest(z)["small.json"]
        self.assertEqual(extract(buf.getvalue(),"small.json",entry),b"data")
        with self.assertRaises(ValueError):
            extract(buf.getvalue(),"other.json",entry)
        with self.assertRaises(ValueError):
            extract(buf.getvalue(),"small.json",dict(entry,crc=0))

    def test_reject_escape(self):
        buf=BytesIO()
        with zipfile.ZipFile(buf,"w") as z:
            z.writestr("../other",b"x")
        with zipfile.ZipFile(buf) as z,self.assertRaises(ValueError):
            manifest(z)

    def test_range_bounds(self):
        w=Window(lambda start,end:b"x"*(end-start))
        self.assertEqual(w.read(4),b"xxxx")
        self.assertEqual(w.tell(),4)
        with self.assertRaises(ValueError):
            w.read(4*MB+1)
        with self.assertRaises(OSError):
            w.seek(-1)
        with self.assertRaises(ValueError):
            Window(lambda a,b:b"").read(1)


class ScopeTest(unittest.TestCase):
    def test_no_forced_binary_reduction(self):
        z=screen("Which foot is raised?",OPTIONS)
        self.assertEqual((z["prefix"],z["reason"],z["n"]),("foot","four",4))
        self.assertTrue(z["repeated"])
        self.assertFalse(z["lr"])

    def test_native_empties(self):
        z=screen("Which leg?",["Right","Left","",""])
        self.assertTrue(z["lr"])
        self.assertEqual(z["reason"],"empty_field")
        self.assertEqual(screen(["one","two"],OPTIONS)["reason"],"non_string")

    def test_composite_key(self):
        rows=[dict(task_type=k,id="3_0",question="Which hand?",options=OPTIONS)
              for k in ("a","b")]
        names={"OmniSpatial-train/"+k+"/3.png" for k in ("a","b")}
        ids,detail,stats=bundles(rows,names)
        self.assertEqual((len(ids),len(detail),stats["images"]),(2,2,2))
        with self.assertRaises(ValueError):
            bundles(rows,{})

    def test_cross_view_choices(self):
        side=dict(question="Which hand does the person use?")
        a=dict(question="From camera, where is the person facing?",options=["left","right"])
        b=dict(question="Where is the person looking?",options=["Right","Left"])
        r=audit(side,a,b)
        self.assertTrue(r["common_single_noun"] and r["same_choice_multiset"])
        self.assertFalse(r["same_slot_sequence"] or r["both_facing"])
        self.assertTrue(r["ego_looking"])

    def test_video_prefix(self):
        data=dict(id="PerceptronAI/EgoHome",sha=EGO_REV,cardData=dict(license="cc-by-nc-4.0"),
            siblings=[dict(rfilename=f"data/test/012345abcdef_{j}.mp4") for j in (1,2)])
        self.assertEqual(ego(data)["prefixes"],1)
        data["siblings"].append(data["siblings"][0])
        with self.assertRaises(ValueError):
            ego(data)


class ImageTest(unittest.TestCase):
    def test_independent_recount(self):
        rng=np.random.default_rng(17)
        def random64():
            return int.from_bytes(rng.bytes(8),"big")
        records={i:dict(sha=i,pixel=i,bits=random64(),basic=random64(),mirror=random64()) for i in range(20)}
        left=set(range(10))
        records[10]["bits"]=records[0]["bits"]^31
        records[11]["bits"]=records[1]["bits"]^63
        records[12]["mirror"]=records[2]["basic"]^15
        records[13]["basic"]=records[3]["mirror"]^15
        records[14]["basic"]=records[4]["basic"]^15
        records[15]["pixel"]=records[5]["pixel"]
        direct={(i,j) for i in records.keys()-left for j in left if check_pair(records[i],records[j])}
        self.assertEqual(direct,{(10,0),(12,2),(13,3),(14,4),(15,5)})
        hits,_=recount(records,left)
        self.assertEqual(direct,hits)


if __name__=="__main__":
    unittest.main()
