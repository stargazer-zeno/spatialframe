"""Test R1 parsing and public geometry on synthetic questions and receipts.

Run with unittest discovery. No benchmark labels, model, or network are used.
"""
import inspect
import unittest

from mirrorframe import frame_geometry_v2 as geo


class DualFrame(unittest.TestCase):
    options = ["B. Right", "A. Left"]

    def test_parser_isolation(self):
        self.assertEqual(list(inspect.signature(geo.parse_reference_frame).parameters), ["question", "options"])
        with self.assertRaises(TypeError):
            geo.parse_reference_frame("Which hand?", self.options, id="body")
        self.assertEqual(geo.parse_reference_frame("Which hand?", ["red", "blue"]), geo.OTHER)
        self.assertEqual(geo.parse_reference_frame("What color is it?", self.options), geo.OTHER)

    def test_main_clause(self):
        for q, expected in [
            ("On the right side of the picture, which hand is not holding a cup?", geo.BODY),
            ("Which of the four limbs of the cat on the left side of the picture is bent?", geo.BODY),
            ("On which side of the image’s vertical centerline is the hand?", geo.IMAGE),
            ("Not from the viewer's perspective, which hand holds the door?", geo.BODY),
            ("Is it to the viewer's left of the cat?", geo.RELATIVE),
            ("从画面（观察者）视角看，球位于人的左侧还是右侧？", geo.RELATIVE),
            ("它处于画面的左侧还是右侧？", geo.IMAGE),
            ("属于其自身的左侧还是右侧？", geo.BODY),
        ]:
            with self.subTest(q=q):
                self.assertEqual(geo.parse_reference_frame(q, self.options), expected)
        self.assertEqual(geo.parse_reference_frame("Which one?", ["left front","right front","left hind","right hind"]), geo.BODY)

    def test_physical_boundaries(self):
        for x, u, index, flag in [(0.4,.5,1,"clean"),(.5,.6,0,"clean"),(.2,.72,1,"straddle_resolved"),
                                  (.4,.68,0,"straddle_resolved"),(.3,.76,None,"centerline_ambiguous")]:
            d = geo.screen_geometry(geo.IMAGE, self.options, (x,0,u,1))
            self.assertEqual((d["index"], d["flags"]), (index, [flag]))
            self.assertAlmostEqual(d["margin"], x+u-1)
        self.assertIsNone(geo.box([0,0,110,50],(100,50)))
        self.assertIsNone(geo.box([0,0,float("nan"),5],(100,50)))

    def test_relative(self):
        owner = (0.,0.,1.,1.)
        for target, idx in [((.5,0,.58,1),0),((.45,0,.56,1),None),((.1,0,.3,1),1)]:
            self.assertEqual(geo.screen_geometry(geo.RELATIVE,self.options,target,owner)["index"],idx)
        self.assertEqual(geo.screen_geometry(geo.RELATIVE,self.options,owner)["flags"], ["unavailable"])

    def test_paw_overlap(self):
        item = dict(category="animal", options=["left front","right front","left hind","right hind"])
        p = dict(target_box=[100,100,300,300], paw_centers={"left_hind":[200,200]})
        d = geo.body_geometry(item, {}, p)
        self.assertEqual((d["index"], d["flags"]), (2, ["clean"]))
        self.assertAlmostEqual(d["margin"], 1.)
        p["paw_centers"]["right_hind"] = [300,300]
        self.assertEqual(geo.body_geometry(item, {}, p)["flags"], ["multi_limb_overlap"])

    def test_independent_cluster_recount(self):
        from v2_r1_evaluate import statistics
        from v2_r1_recount import verify_section
        units = [("shared",[("a",0),("b",1)]),("shared",[("c",1)]),("separate",[("d",0)])]
        banks = []
        for seed in range(3):
            bank = {}
            for j,k in enumerate("abcd"):
                bank[k] = {"Init":[0,1],"R-Marked":[1,0],"SFT-Cyclic":[1,1],
                           "FrameGuard-R1":[(seed+j)%2]*2}
            banks.append(bank)
        main = statistics(units,banks)
        verify_section([(group,dict(keys)) for group,keys in units],banks,main)
        main["Circular"]["paired"]["FrameGuard-R1 minus Init"]["fixed"][0]+=1
        with self.assertRaises(ValueError):
            verify_section([(group,dict(keys)) for group,keys in units],banks,main)
