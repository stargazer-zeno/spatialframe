"""Public synthetic and provenance checks for the VISOR training audit.

Usage: python -B -m unittest discover -s tests -p 'test_mq22*.py' -v.
"""
from hashlib import sha1, sha256
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq22_source import check,manifest
from mq22_extract import one
from mq22_contact import distinct,geometry,group,labels,locate,overlap,support,vocabulary


def dual(i,person="participant",video=None):
    # i is 2*anatomical + screen for the name 'apple'.
    side,screen = divmod(i,2)
    return dict(person=person,order=side^screen,video=video or str(i),clip="c",status="eligible",
                hands=[[10.,10.],[90.,10.]],separated=True,
                targets=[dict(side=side^k,point=[12.+76*(screen^k),10.],name=n,levels=[])
                         for k,n in enumerate(("apple","pot"))])


def polygon(n,id_,x,contact=None):
    cls = {"left hand":300,"right hand":301}.get(n,3)
    return dict(name=n,id=id_,class_id=cls,exhaustive="y",in_contact_object=contact,
                segments=[[[x,400],[x+50,400],[x+50,450],[x,450]]])


class Source(unittest.TestCase):
    def test_pins_and_drift(self):
        data = b"example"
        h = sha256(data).hexdigest()
        self.assertEqual(check(data,(7,sha1(b"blob 7\x00example").hexdigest())),h)
        self.assertEqual(check(data,(7,h)),h)
        for row in ((7,"0"*64),(8,h)):
            with self.assertRaises(ValueError):
                check(data,row)

    def test_wrong_split_and_empty_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"index"
            for value in ([],[dict(type="file",path="val/P01_01.json")]):
                file.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    manifest(file)

    def test_independent_geometry_and_mask_order(self):
        parts = [polygon("right hand","r",300,"b"),polygon("left hand","l",1200,"a"),
                 polygon("apple","a",1190),polygon("pot","b",330)]
        r = one(dict(annotations=parts))
        self.assertEqual(r,one(dict(annotations=parts[::-1])))
        self.assertEqual(r["order"],1)
        self.assertEqual(r["hands"][0],[325.,425.])
        self.assertEqual([(t["name"],t["side"]) for t in r["targets"]],[("apple",0),("pot",1)])
        parts[3]["exhaustive"]="n"
        self.assertEqual(len(one(dict(annotations=parts))["targets"]),1)
        parts[0]["in_contact_object"]="a"
        self.assertEqual(one(dict(annotations=parts))["status"],"shared_contact")

    def test_geometry_rejection(self):
        parts = [polygon("right hand","r",300,"b"),polygon("left hand","l",2400,"a")]
        self.assertEqual(one(dict(annotations=parts))["status"],"unexpected VISOR coordinates")


class Support(unittest.TestCase):
    def test_distinct_sources_against_brute_force(self):
        choices = [set(),{0},{0,1},{1,2},{2,3},{0,1,2,3}]
        for cells in itertools.product(choices,repeat=4):
            independent = any(len(set(s))==4 for s in itertools.product(*cells))
            self.assertEqual(distinct(cells),independent)

    def test_four_cells_and_identical_person(self):
        rows = [dual(i) for i in range(4)]
        got = support(rows,True)
        self.assertEqual(got["totals"],[1,1,1,1])
        self.assertEqual(got["same_person_keys"],1)
        self.assertEqual(got["different"],dict(person=0,video=1,clip=1))
        self.assertEqual(support(rows)["four"],2)
        self.assertEqual(support(rows[:-1]*3,True)["four"],0)

    def test_rich_video_does_not_substitute_people(self):
        rows = [dual(i,"p"+str(i)) for i in range(4)]
        self.assertEqual(support(rows,True)["different"]["person"],1)
        rows[0]["person"]=rows[1]["person"]
        self.assertEqual(support(rows,True)["different"]["person"],0)
        self.assertEqual(support(rows,True)["different"]["video"],1)

    def test_empty_and_tie_counted(self):
        row = dual(0)
        row["order"] = None
        got = group([row])
        self.assertEqual(got["dual"]["ties"],1)
        self.assertEqual(got["geometry"]["all"]["frames"],0)
        self.assertEqual(got["pair_support"]["four"],0)
        self.assertEqual(group([])["source"]["frames"],0)


class Controls(unittest.TestCase):
    def test_reversed_identity_and_double_errors(self):
        row = dual(1)
        ok = geometry([row])["nearest"]
        self.assertEqual([ok["both_position"],ok["both_answer"]],[1,0])
        a,b = row["targets"]
        a["point"],b["point"] = b["point"],a["point"]
        for k in ("nearest","assignment"):
            s = geometry([row])[k]
            self.assertEqual([s["both_position"],s["both_steps"],s["both_answer"],s["cancelled"]],[0,0,1,1])

    def test_assignment_cannot_use_truth(self):
        hands = [[0,0],[10,0]]
        objects = [[2,0],[3,0]]
        x = locate(hands,objects)
        self.assertEqual(x["nearest"],[0,0])
        self.assertEqual(x["assignment"],[0,1])
        self.assertEqual(locate(hands,objects[::-1])["assignment"],[1,0])
        self.assertEqual(locate(hands,[[5,0]]*2),dict(nearest=[None,None],assignment=[None,None]))

    def test_person_group_vote(self):
        vote = labels([dual(0,"a")]*30+[dual(2,"b")])
        self.assertEqual(vote("a","apple"),1)
        self.assertEqual(vote("b","apple"),0)
        self.assertIsNone(vote("c","missing"))
        self.assertIsNone(labels([dual(0,"a"),dual(2,"b")])("c","pot"))

    def test_exact_words(self):
        q = ["holding a POT.", "held a teapot", "touch the tea cup!", "touch the tea cup!"]
        s = overlap(q,{("pot",),("tea","cup")})["groups"]
        self.assertEqual(s["all_match"],dict(n=3,unique=2))
        self.assertEqual(s["hold_match"]["n"],1)
        self.assertEqual(s["touch_match"]["n"],2)
        rows = [dual(i,"p"+str(i)) for i in range(4)]
        self.assertEqual(vocabulary(rows,True,True,True),{("apple",),("pot",)})
        self.assertFalse(vocabulary(rows[:3],True,True,True))
