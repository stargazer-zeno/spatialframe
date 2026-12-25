"""Regression checks for mq9 sampling and pairing. Run unittest discover -s tests -p test_mq9.py."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq8_vlm import requests, identity_requests
from mq9_views import project, select_times, timed, timestamps
from mq9_probe import grouping, objective, fit, measure


class MultiViewTests(unittest.TestCase):
    def test_world_projection_and_distortion(self):
        cam = (np.diag([100.,100.,1.]),(.1,0,0,0),np.eye(3),np.array([1.,0.,1.]))
        uv,z = project(np.array([[1.,0.,1.]]),cam)
        np.testing.assert_allclose(uv,[[110,0]])
        np.testing.assert_allclose(z,[2])

    def test_early_unreliable_frames_keep_original_index(self):
        frames = np.array([5,6,9,19,35,63])
        keep = select_times(frames,np.array([False,True,True,True,True,True]),
                            np.array([True,True,True,True,True,False]))
        self.assertEqual(keep,[1,3,4])

    def test_lag_filter_and_one_member_stratum(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            for c,delta in zip("ab",[[0]*4,[200,3000,3001,200]]):
                path = data/f"s_000_{c}.txt"
                path.write_text("".join(f"frame_{33333*i+v}_{i}\n" for i,v in enumerate(delta+[0]*5)))
            frames = [dict(frame=i,points=[[[i==3,0],[i!=3,0]]]) for i in range(4)]
            block = dict(session="s",seq=0,cams=["a","b"],score=[],frames=frames)
            self.assertEqual(timed(data,block)[:2],(2,0))
            path.write_text("frame_1_1\n")
            with self.assertRaises(AssertionError):
                timestamps(path)

    def test_derangement_preserves_people_camera_side_and_marginals(self):
        t = [dict(session=s,seq=1,frame=f,camera=c,left=v^(c==1),lag_us=50)
             for s in "ab" for v in (0,1) for f in range(10*v,10*v+3) for c in (0,1)]
        sham,mixed = grouping(t)
        self.assertTrue(mixed.all())
        self.assertEqual(sorted(sham),list(range(1,len(t),2)))
        for i,j in enumerate(sham):
            for k in ("camera","session","left","seq"):
                self.assertEqual(t[2*i+1][k],t[j][k])
            self.assertNotEqual(t[2*i+1]["frame"],t[j]["frame"])
        with self.assertRaises(AssertionError):
            grouping(t[:2])
        t[1]["lag_us"] = 5000
        with self.assertRaises(AssertionError):
            grouping(t)

    def test_loss_and_gradient(self):
        rng = np.random.default_rng(22)
        x = rng.normal(size=(12,4))
        s = np.tile([1,-1],6)
        z = rng.normal(size=12)
        w = rng.normal(size=4)
        for paired in (False,True):
            def fun(v):
                return objective(v,x,z,s,paired)
            eps = np.eye(4)*1e-6
            g = [(fun(w+d)[0]-fun(w-d)[0])/2e-6 for d in eps]
            np.testing.assert_allclose(fun(w)[1],g,atol=1e-7)
        self.assertGreater(objective(w,x,z,s,True)[0],objective(w,x,z,s,False)[0])

    def test_holdout_cannot_change_fit(self):
        rng = np.random.default_rng(39)
        x = rng.normal(size=(8,7))
        z = np.zeros(8)
        y = np.tile([0,1],4)
        train = np.array([True,True,False,False])
        for mode in ["sync","single","sham"]:
            def learn(a):
                return fit(a,z,y,mode,train,np.array([3,1,7,5]))
            changed = x.copy()
            changed[4:]=99
            for a,b in zip(learn(x),learn(changed)):
                np.testing.assert_array_equal(a,b)

    def test_fixed_screen_is_half_and_never_jointly_correct(self):
        y = np.tile([1,0],8)
        r,_ = measure(np.ones(16),y,np.arange(8),np.zeros(8,bool))
        self.assertEqual((r["correct"],r["pairs"],r["flips"]),(8,0,0))

    def test_transfer_prompt_equivalence(self):
        q = [dict(id="t",object="obj")]
        old = [r for r in requests(q,{"t":[1,2]},0,True) if r[0].startswith("idn")]
        self.assertEqual(old,list(identity_requests(0)))
