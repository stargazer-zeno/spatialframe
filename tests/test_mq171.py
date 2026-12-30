"""Synthetic checks of MQ171 geometry and counting. Run unittest discovery."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq171_segment as seg


def sample(depths=(1000,1400,1400,1000), image=None, ok=True):
    uv = np.array(image if image is not None else [[100,800],[300,800],[100,400],[300,400]])
    k = np.array([[800.,0,200],[0,800,600],[0,0,1]])
    rays = np.c_[uv,np.ones(4)] @ np.linalg.inv(k).T
    x = rays*np.asarray(depths)[:,None]
    data, _ = seg.measure(x[None], k[None], np.array([ok]))
    return data, seg.classify(data)


class Order(unittest.TestCase):
    def test_tied_mid(self):
        d, p = sample()
        self.assertTrue(p["far_flip"][0] and p["cross_h_tie"][0])
        self.assertFalse(p["knee_h"][0])
        np.testing.assert_allclose(d["dz"][0], [-400,400,0,0])

    def test_harmonic_is_not_arithmetic(self):
        d,p = sample([1000,1900,3000,1900])
        self.assertAlmostEqual(d["dz"][0,2], -400.)
        self.assertAlmostEqual(d["dz"][0,3], 100.)
        self.assertTrue(p["far_h_m"][0])
        self.assertTrue(p["matched_knee_h_strong"][0])

    def test_flip_without_knee_change(self):
        _,p = sample([1000,1100,1600,1000])
        self.assertTrue(p["far_flip"][0])
        self.assertTrue(p["far_ankle_h"][0])
        self.assertFalse(p["far_knee_h"][0])

    def test_same_order(self):
        _,p = sample([1400,1200,1300,1000])
        self.assertTrue(p["matched"][0])
        self.assertFalse(p["knee_h"][0] or p["ankle_h"][0])

    def test_boundary(self):
        self.assertTrue(sample([1100,1000,1000,1100])[1]["far"][0])
        self.assertTrue(sample([1099,1000,1000,1100])[1]["near_flip"][0])

    def test_endpoint_tie(self):
        _,p = sample([1000,1000+1e-8,1200,1000])
        self.assertTrue(p["endpoint_tie"][0])
        self.assertFalse(p["flip"][0])

    def test_swap(self):
        a,p = sample([1000,1400,1100,1000])
        b,q = sample([1400,1000,1000,1100])
        np.testing.assert_allclose(a["dz"],-b["dz"])
        self.assertTrue(all(np.array_equal(p[k],q[k]) for k in p))

    def test_invalid(self):
        self.assertFalse(sample(ok=False)[1]["valid"][0])
        self.assertFalse(sample([1000,1200,-1000,900])[1]["inside"][0])

    def test_outside(self):
        for x,y in ((3840,5),(12,2160),(-1,5)):
            _,p = sample(image=[[x,y],[300,800],[100,400],[300,400]])
            self.assertTrue(p["valid"][0])
            self.assertFalse(p["inside"][0])

    def test_overlap(self):
        _,p = sample(image=[[100,400],[300,800],[100,400],[300,400]])
        self.assertTrue(p["far"][0])
        self.assertFalse(p["usable"][0])

    def test_reversed_screen(self):
        _,p = sample(image=[[300,800],[100,800],[100,400],[300,400]])
        self.assertTrue(p["far_flip"][0])
        self.assertFalse(p["matched"][0])

    def test_separation(self):
        self.assertFalse(seg.spaced(np.array([[5,5],[5,305]])))
        self.assertFalse(seg.spaced(np.array([[5,5],[80,5]])))
        self.assertTrue(seg.spaced(np.array([[5,5],[81,5]])))

    def test_group_denominators(self):
        cells = dict(win=np.array([1,2,0]),n=np.array([4,2,0]))
        r = seg.rates(cells, cells, "win", "n")
        self.assertAlmostEqual(r["mean"],.625)
        self.assertEqual(r["leave_one"], [.25,1])
        self.assertEqual(r["eligible_subjects"], 2)

    def test_frame_selection(self):
        d = dict(frame=np.array([0,1,50,0]), clip=np.array([0,0,0,1]),subject=np.array([1,1,1,2]))
        _,p = sample()
        r,c = seg.summarize(d,{k:np.full((4,3),v[0]) for k,v in p.items()},50)
        self.assertEqual(r["counts"]["far_flip"],9)
        self.assertEqual(c["total"][:2],[6,3])
