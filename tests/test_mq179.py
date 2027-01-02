"""Synthetic checks for MQ179 occlusion, question and paired capture.

python -B -m unittest discover -s tests -p 'test_mq179.py' -v
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq179_views as v
from mq179_capture import controls
from mq176_views import prompts


def fixture():
    a = np.zeros((7,8,3),dtype=np.uint8)
    b = a.copy()
    a[1,0,0] = b[1,0,2] = 255
    masks = np.zeros((2,7,8),dtype=bool)
    masks[0,2,1:4] = masks[1,4,2:5] = True
    masks[0,3,1] = masks[1,5,2] = True
    return [Image.fromarray(x) for x in (a,b)],masks


def source(r):
    images = fixture()[0]
    text = prompts("Which hand of the person in the gray box is holding the tennis racket?","hand")
    stamp = dict(rgb=[sha256(im.tobytes()).hexdigest() for im in images],
                 texts={k:sha256(t.encode()).hexdigest() for k,t in text.items()})
    return images,text,stamp


def request():
    return dict(request=dict(name="tennis_racket",size=[8,7]),pair=v.encode(fixture()[1]))


class Cross(unittest.TestCase):
    def test_masks(self):
        images,m = fixture()
        np.testing.assert_array_equal(m,v.decode(v.encode(m),(8,7)))
        z = v.mask_views(images,m)
        for i,k in enumerate("TC"):
            for before,after in zip(images,z[k]):
                np.testing.assert_array_equal(np.asarray(before)[~m[i]],np.asarray(after)[~m[i]])
                self.assertTrue((np.asarray(after)[m[i]]==128).all())

    def test_reject_shape(self):
        im,m = fixture()
        m[1,5,[2,3]] = [False,True]
        with self.assertRaises(ValueError):
            v.mask_views(im,m)

    def test_wrist_guard(self):
        im,m = fixture()
        im[1].putpixel((1,2),(1,2,3))
        with self.assertRaises(ValueError):
            v.mask_views(im,m)

    def test_overlap(self):
        im,m = fixture()
        m[1] = m[0]
        with self.assertRaises(ValueError):
            v.mask_views(im,m)

    def test_no_generic_or_wrong_noun(self):
        for name in ("object","baseball"):
            with self.assertRaises(ValueError):
                v.generic(source(None)[1],name)

    def test_crossing(self):
        with patch.object(v,"original",source):
            ims,t,z = v.render(request())
            for k in v.CELLS:
                self.assertEqual(z[k]["rgb"],z["G"+k[1]]["rgb"])
                self.assertEqual(z[k]["texts"],z[k[0]+"O"]["texts"])
            self.assertEqual(t["G"],{k:y.replace("tennis racket","object") for k,y in t["Q"].items()})

    def test_schedule(self):
        self.assertEqual(set(v.schedule(0)),set(v.CELLS)-{"QO"})
        for cell in v.CELLS[1:]:
            first = Counter(v.schedule(i)[cell][0] for i in range(15))
            self.assertEqual(first,dict(L=5,R=5,B=5))
        first = Counter(next(iter(v.schedule(i))) for i in range(75))
        self.assertEqual(set(first.values()),{15})

    def test_calls_and_grid(self):
        def mock(*args):
            return dict(grid=[[1],[1]],scores=np.zeros((2,14)),tokens=[7,7],seconds=1.)
        with patch.object(v,"original",source), patch("mq179_capture.measure",side_effect=mock) as f:
            r = request()
            _,_,stamp = v.render(r)
            data,sec = controls(None,None,None,None,r,stamp,0,False)
            self.assertEqual((len(data["values"]),sec,f.call_count),(5,15.,15))
            with self.assertRaises(ValueError):
                controls(None,None,None,None,r,{},0,False)
            self.assertEqual(f.call_count,15)
