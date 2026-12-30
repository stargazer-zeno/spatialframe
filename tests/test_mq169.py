"""Synthetic checks for MQ169. Run unittest discovery with test_mq169.py."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
import numpy as np
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq169_source as src
import mq169_coverage as cov
from mq169_compat import direct, summarize
from mq169_joint import auto_pair, ordered_pair


def sample():
    return {"joint_names": sorted(src.JOINTS), "images": [{
        "im_file": "unit1.jpg", "is_train": False, "keypoints": [44332211],
        "anns": [{"kp0": 0, "kp1": 1, "label": 643210, "votes": [928321]}]
    }]}


def archive(row):
    buf = BytesIO()
    with ZipFile(buf, "w") as f:
        f.writestr("x/data.json", json.dumps(row))
    return buf.getvalue()


class Index(unittest.TestCase):
    def test_unknown_scalars_never_decoded(self):
        obj = sample()
        obj["extra"] = {"kp0": "excluded", "nested": [{"kp1": "omit"}]}
        with patch.object(src.json, "loads", wraps=json.loads) as fn:
            result = src.project(json.dumps(obj))
        tokens = [call.args[0] for call in fn.call_args_list]
        for token in ["643210", "928321", "44332211", '"excluded"', '"omit"']:
            self.assertNotIn(token, tokens)
        self.assertEqual(result["images"][0]["anns"], [{"kp0":0,"kp1":1}])

    def test_payload_invariance(self):
        obj = sample()
        a = src.extract(archive(obj), None)
        im = obj["images"][0]
        im["anns"][0]["label"] = ["{\",]", "q"]
        im["keypoints"] = [{"label": 2}]
        im["occluded"] = None
        b = src.extract(archive(obj), None)
        self.assertEqual(a["records"], b["records"])
        self.assertNotEqual(a["meta"], b["meta"])
        self.assertNotIn("unit1", str(b))

    def test_pin(self):
        buf = archive(sample())
        src.extract(buf, sha256(buf).hexdigest())
        with self.assertRaises(ValueError):
            src.extract(buf, "0"*64)

    def test_bad_input(self):
        doc = json.dumps(sample())
        for v in [doc+"{}", doc[:-1], doc.replace('"kp0"', '"zp0"'),
                  doc.replace('"kp0"', '"kp0": 0, "kp0"'), doc.replace("false", "3"),
                  doc.replace("643210", "oops")]:
            with self.assertRaises(ValueError):
                src.project(v)

    def test_bad_indices(self):
        for index in (True, -1, 14, 1, 1.5):
            obj = sample()
            obj["images"][0]["anns"][0]["kp0"] = index
            with self.assertRaises(ValueError):
                src.extract(archive(obj), None)

    def test_schema(self):
        d = sample()
        d["joint_names"][0] = "unknown"
        with self.assertRaises(ValueError):
            src.extract(archive(d), None)

    def test_release_shape(self):
        for n in (0, 1, 1000):
            with self.assertRaises(ValueError):
                cov.report(dict(meta={}, joints=sorted(src.JOINTS),
                                records=[[str(i), True, []] for i in range(n)]))


class Coverage(unittest.TestCase):
    def test_laterality(self):
        for a,b in (("neck", "head"), ("right_ankle", "left_knee"),
                    ("right_wrist", "right_wrist"), ("left_wrist", "head")):
            self.assertIsNone(cov.pair_type(a,b))
        self.assertEqual(cov.pair_type("right_elbow","left_elbow"), "elbow")

    def test_multiplicity(self):
        names = ["left_ankle", "right_ankle", "neck", "head", "left_knee",
                 "right_knee", "right_wrist", "left_wrist", "left_hip", "right_hip"]
        r = [("a",True,[(0,1),(1,0),(4,5),(6,7),(2,3)]),
             ("b",True,[(8,9),(0,2),(1,3),(3,5),(4,0)]),
             ("c",True,[(7,6),(1,3),(0,3),(0,8),(3,8)])]
        t = cov.summarize(r,names)
        self.assertEqual(t["repeated"], 1)
        self.assertEqual(t["groups"]["ankle"]["distinct"],1)
        self.assertEqual(t["groups"]["lower"]["images"],1)
        self.assertEqual(t["groups"]["target"], dict(images=2, pairs=5, distinct=4,
                                                   left_first=3, right_first=2))
        self.assertEqual(t["target_sets"], {"none":1,"wrist":1,"ankle+knee+wrist":1})
        self.assertEqual(t["target_count"], {"0":1,"1":1,"4":1})

    def test_consistent_reindexing(self):
        names = sorted(src.JOINTS)
        pairs = [(i,i+7) for i in range(5)]
        a = cov.summarize([(0,False,pairs)],names)
        b = cov.summarize([(0,False,[(13-i,13-j) for i,j in pairs])],names[::-1])
        self.assertEqual(a,b)

    def test_duplicate_id(self):
        rows = [[sha256(str(i).encode()).hexdigest(),i<1000,[[0,1]]*5]
                for i in range(2000)]
        rows[-1][0] = rows[0][0]
        with self.assertRaisesRegex(ValueError,"identities"):
            cov.report(dict(meta={},records=rows,joints=sorted(src.JOINTS)))

    def test_critical(self):
        self.assertEqual([cov.critical(n) for n in (0,5,6,10,20,30)],
                         [None,None,6,9,15,21])

    def test_power(self):
        self.assertAlmostEqual(cov.sensitivity(6)["power"]["60"], .6**6+.4**6)
        self.assertEqual(cov.sensitivity(5)["power"]["70"], 0)
        self.assertLess(cov.sensitivity(40)["power"]["60"], cov.sensitivity(40)["power"]["70"])


class Alignment(unittest.TestCase):
    def setUp(self):
        self.a, self.b = (4.,9.), (23.,10.)
        z = np.zeros((23,31))
        z[:,16:] = 3.
        self.maps = np.stack([z, z[:,::-1]])

    def test_axis_and_mirror(self):
        for mult in (-1,1):
            for flip in (False,True):
                for swap in (False,True):
                    points, maps = (self.a,self.b), self.maps*mult
                    if flip:
                        maps = maps[::-1]
                        points = [(30-x,y) for x,y in points]
                    if swap:
                        points = points[::-1]
                    self.assertEqual(ordered_pair(maps,points), -mult if swap else mult)

    def test_insufficient(self):
        for pt in (None,(-1,0),(32,10),(4,20),(11,9)):
            self.assertEqual(ordered_pair(self.maps,(self.a,pt)),0)
        for maps in (self.maps*0, self.maps[[0,0]],self.maps*1e-15):
            self.assertEqual(ordered_pair(maps,(self.a,self.b)),0)

    def test_coordinates(self):
        for bad in (np.nan,np.inf):
            with self.assertRaises(ValueError):
                ordered_pair(self.maps,(self.a,(bad,1)))
        with self.assertRaises(ValueError):
            ordered_pair(self.maps[0],(self.a,self.b))

    def test_auto(self):
        for joint,idx in (("ankle",15),("knee",13),("wrist",9)):
            p = np.zeros((133,3))
            p[idx] = [*self.b,.5]
            p[idx+1] = [*self.a,1.]
            self.assertEqual(auto_pair(self.maps,p,joint,"left"),-1)
            self.assertEqual(auto_pair(self.maps,p,joint,"right"),1)
            p[idx,2] = .49
            self.assertEqual(auto_pair(self.maps,p,joint,"right"),0)

    def test_invalid_order(self):
        for joint,side in (("toe","left"),("ankle","screen")):
            with self.assertRaises(ValueError):
                auto_pair(self.maps,np.zeros((133,3)),joint,side)


class Compatibility(unittest.TestCase):
    def test_direct_swap_rounded_coordinates(self):
        rng = np.random.default_rng(17)
        z = rng.normal(size=(47,34)).astype("float32")
        v = np.stack([z,z[:,::-1]])
        for a,b in [((0.,46.),(33.8,.1)),((2.5,3.5),(23.5,26.5)),
                    ((12.,14.),(20.,14.)),((12.,14.),(19.99,14.))]:
            for x,y in ((a,b),(b,a)):
                self.assertEqual(direct(v,(x,y)), ordered_pair(v,(x,y)))

    def test_disagreement_partition(self):
        rows = [("foot",1,1,True,False), ("foot",1,-1,True,True),
                ("leg",1,0,True,False), ("foot",0,1,True,False),
                ("foot",0,0,False,False)]
        self.assertEqual(summarize(rows), dict(n=5, unavailable=1, unstable=1, swapped=1,
                         old_answered=3, new_answered=3, both=2, same=1, reverse=1,
                         lost=1, gained=1, neither=1))
