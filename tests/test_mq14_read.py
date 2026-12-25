"""Synthetic MQ14 input, seal and admission tests. Run via unittest discover."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq8_data import dump
from mq14_data import MODES, PER_GROUP
from mq14_infer import prepare_views
from mq14_methods import methods
from mq14_read import align, decide, load_model, score
from mq14_stats import summarize, VARIANTS


class TestInterventions(unittest.TestCase):
    def test_pixels_unchanged_resize_and_solid(self):
        from PIL import Image
        blue = Image.new("RGB",(5,4),"blue")
        red = Image.new("RGB",(6,7),"red")
        def ref(im):
            return dict(path="",sha="",rgb="",size=list(im.size))
        x = dict(paths=[ref(im) for im in (blue,blue,red,blue)],size=[5,4],gray=[1])
        with patch("mq14_infer.pixels",side_effect=[blue,blue,red,blue]):
            views = list(prepare_views(None,x))
        self.assertEqual([im.size for im in views],[(5,4)]*4)
        self.assertEqual([im.getpixel((0,0)) for im in views],
                         [(0,0,255),(128,128,128),(255,0,0),(0,0,255)])
        self.assertEqual(blue.getpixel((1,1)),(0,0,255))

    def test_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            f = run/"gpu"/"m"
            f.mkdir(parents=True)
            (f/"config.json").write_text("{}")
            dump(f/"seal.json",dict(files={k+".json":"" for k in ("config","cost")}))
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                load_model(run,"m",{})
            files = {k:"" for k in ("config.json","logits.jsonl","throughput.json","cost.json")}
            (f/"seal.json").write_text(json.dumps(dict(files=files)))
            with self.assertRaisesRegex(ValueError,"digest"):
                load_model(run,"m",{})

    def test_no_labels_before_both_seals(self):
        with patch("mq14_read.manifest",return_value={"split":"dev"}), \
                patch("mq14_read.labels") as read, \
                patch("mq14_read.load_model",side_effect=[({},{}),ValueError("partial")]):
            with self.assertRaisesRegex(ValueError,"partial"):
                score(Path("unused"))
            read.assert_not_called()

    def test_alignment_and_competition(self):
        n = 4
        y = np.tile([3,1,0,2,1,3,2,0],(n,1))
        swapped = y.copy()
        swapped[::2] = y[::2][:,[0,1,6,7,4,5,2,3]]
        swapped[1::2] = y[1::2][:,[4,5,2,3,0,1,6,7]]
        target = {m:swapped if m.startswith("swap") else y for m in MODES}
        desired = np.hstack([target[m] for m in MODES]+[np.tile(np.arange(4).repeat(4),(n,1))])
        rng = np.random.default_rng(3)
        order = rng.uniform(size=(n,PER_GROUP,4)).argsort(-1)
        z = (order==desired[...,None]).astype(float)
        s,single = align(z,order)
        result = {v:methods(s,single,v) for v in VARIANTS}
        stats = summarize(s,target,np.array([0,0,1,2]),result,single)
        self.assertTrue(all(stats["methods"]["full"][k]["correct"]==n*8
                            for k in ("route","direct","single","single_joint")))
        self.assertEqual(stats["swap"]["single"]["change"]["both"],4*n)
        self.assertEqual(stats["single"]["mean"]["correct"],4*n)
        self.assertFalse(decide(stats,"dev")["route"])
        self.assertFalse(decide(stats,"hold")["evidence"])
        for v in stats["route_vs"]["full"].values():
            v.update(mean=.05,ci=[.01,.08])
        self.assertTrue(decide(stats,"dev")["route"])
        stats["route_vs"]["full"]["neighbor"]["ci"] = [0.,.1]
        self.assertFalse(decide(stats,"dev")["route"])
        self.assertTrue(decide(stats,"hold")["route"])
        del stats["route_vs"]["full"]["neighbor"]
        with self.assertRaisesRegex(ValueError,"Missing control"):
            decide(stats,"dev")
