"""Synthetic MQ172 direction, covariance and accounting tests for unittest."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq172_axes import project
from mq172_stats import aggregate, blocks, setup, sign, summary, paired


def standing():
    x = np.array([[120,700,100],[-120,700,-100],[0,0,0],[0,-500,0],
                  [100,0,0],[-100,0,0],[200,-400,0],[-200,-400,0]],float)
    rot = np.array([np.eye(3),np.diag([-1,1,-1]),[[0,0,1],[0,1,0],[-1,0,0]]])
    e = np.concatenate((rot,np.tile([0.,0.,4000.],(3,1))[:,:,None]),axis=-1)
    k = np.array([[1100.,0,1920],[0,1100,1080],[0,0,1]])
    return dict(K=np.tile(k,(1,3,1,1)),E=e[None],x=x[None],ok=np.ones((1,8),bool),
                frame=np.zeros(1,int),subject=np.zeros(1,int),clip=np.zeros(1,int))


def obs(d):
    return project(d,"cpu")


class Orientation(unittest.TestCase):
    def test_signs(self):
        x = obs(standing())
        np.testing.assert_array_equal(x["hip_b"],[200])
        np.testing.assert_array_equal(x["hip_s"],[[1,-1,0]])
        np.testing.assert_array_equal(x["c"],[[200,-200,-240]])
        np.testing.assert_array_equal(np.sign(x["shoulder_image"]),[[1,-1,0]])

    def test_swap_ankle(self):
        d = standing()
        a = obs(d)
        d["x"][:,[0,1]] = d["x"][:,[1,0]]
        b = obs(d)
        for k in ("hip_b","c","shoulder_b","lateral"):
            np.testing.assert_array_equal(a[k],-b[k])

    def test_swap_hips(self):
        d = standing()
        a = obs(d)
        d["x"][:,[4,5]] = d["x"][:,[5,4]]
        b = obs(d)
        for k in ("hip_b","hip_s","hip_image"):
            np.testing.assert_array_equal(a[k],-b[k])
        self.assertEqual(b["cosine"][0],-1)

    def test_swap_all_sides(self):
        d = standing()
        d["x"] = d["x"][:,[1,0,2,3,5,4,7,6]]
        a,b = obs(standing()),obs(d)
        np.testing.assert_array_equal(a["hip_b"],b["hip_b"])
        for k in ("c","hip_s","shoulder_s"):
            np.testing.assert_array_equal(a[k],-b[k])

    def test_co_rotation(self):
        d = standing()
        q = np.array([[0.,1,0],[0,0,1],[1,0,0]])
        d["x"] = d["x"] @ q.T
        d["E"][...,:3] = d["E"][...,:3] @ q.T
        reference = obs(standing())
        for k,v in obs(d).items():
            np.testing.assert_allclose(v,reference[k],atol=1e-9)

    def test_parallel(self):
        d = standing()
        d["x"][0,4:6] = [[0,100,0],[0,0,0]]
        a = obs(d)
        self.assertFalse(a["hip_axis"][0])
        self.assertTrue(a["shoulder_axis"][0])
        self.assertFalse(setup(a)[1]["main"].any())

    def test_missing(self):
        d = standing()
        d["x"][0,6] = np.nan
        a = obs(d)
        self.assertFalse(a["shoulder_axis"][0])
        self.assertFalse(a["shoulder_image"].any())
        self.assertTrue(setup(a)[1]["main"].all())

    def test_behind(self):
        d = standing()
        d["x"][0,0,2] = -5000
        self.assertFalse(obs(d)["ankle"][0,0])

    def test_threshold(self):
        a = obs(standing())
        a["c"][0] = [100.,99.99,-100.]
        a["hip_s"][0] = [.5,0.,-.5]
        _,m,_,_,_ = setup(a)
        self.assertEqual([int(m[k].sum()) for k in ("main","front","back","side")],[2,1,1,0])

    def test_recompose(self):
        d=standing()
        d["x"][0,5,2] = 150.
        a=obs(d)
        np.testing.assert_allclose(a["hip_s"]*a["c"]+a["lateral"],np.repeat(a["hip_b"][:,None],3,1))

    def test_zero(self):
        np.testing.assert_array_equal(sign(np.array([1e-9,-1e-9,1,-1]),1e-9), [0,0,1,-1])

    def test_partitions(self):
        d=standing()
        s,_ = aggregate(d,obs(d),50)
        p = s["sections"]["main"]["by_method"]["hip"]
        self.assertEqual([p[k] for k in ("match","fixed","wrong","empty")],[2,1,0,1])
        self.assertEqual(s["paired"]["left_mid"]["by_method"]["hip"]["both"],1)
        self.assertEqual(s["paired"]["mid_right"]["by_method"]["hip"]["missing"],1)

    def test_pairs_can_be_wrong_together(self):
        row=paired(np.ones((1,3),bool),np.ones((1,1)),{"y":np.array([[-1,-1,0]])})
        self.assertEqual(row["left_mid"]["by_method"]["y"]["neither"],1)

    def test_empty_is_charged(self):
        row=summary(np.ones((1,3),bool),np.ones((1,1)),dict(camera=np.ones((1,3)),
                    alt=np.array([[0,-1,1]])))["by_method"]["alt"]
        self.assertEqual([row["empty"],row["lost"],row["wrong"]],[1,2,1])

    def test_leave_out(self):
        a=blocks(np.array([0,1]),np.array([[1,1],[1,0]]),np.array([[1,0],[1,0]]),3)
        self.assertEqual(a["leave_one"],[.5,1])
        self.assertEqual(a["mean"],.75)
