"""Synthetic MQ170 checks for unittest discovery, with no historical responses."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq170_policy import scale, risk_order, policies, hashes, pick
from mq170_stats import swaps, random_ref, groups, passes, count
from mq170_score import replay
from mq170_audit import enumerate_swaps


def fixture():
    z = dict(part=np.array(["foot"]*50+["leg"]*14), sha=np.array([str(i) for i in range(64)]),
             old=np.ones(64, int), new=np.ones(64, int), scale=np.ones((64,2)),
             camera=np.ones((64,2)), shift_delta=np.ones((64,2)), count=np.ones(64, int))
    z["new"][:5] = -1
    z["new"][[5,6,61,62,63]] = 0
    return z


class Ranking(unittest.TestCase):
    def test_scale(self):
        v = np.arange(100).reshape(10,10)
        span, n = scale(np.stack((v, 10*v)))
        np.testing.assert_allclose(span, [89.1, 891])
        self.assertEqual(n, 0)

    def test_range(self):
        m = np.zeros((2,10,10))
        m[:,0,0] = 3
        r, n = scale(m)
        self.assertEqual((n, r.tolist()), (2, [3,3]))
        m[0] = 0
        with self.assertRaises(ValueError):
            scale(m)

    def test_signed(self):
        z = fixture()
        z["camera"][0] = [-1,-3]
        z["shift_delta"][0] = [-3,2]
        z["scale"][0] = [2,8]
        r = risk_order(z)
        self.assertEqual([r[k][0] for k in ("margin","raw","shift")], [.375,1,-.25])

    def test_missing(self):
        z = fixture()
        z["count"][0] = 0
        self.assertTrue(np.isposinf(risk_order(z)["shift"][0]))

    def test_bad_view(self):
        z = fixture()
        z["camera"][0,1] = -1
        with self.assertRaises(ValueError):
            risk_order(z)

    def test_quota(self):
        z = fixture()
        f, t = policies(z)
        self.assertEqual(len(f), 8)
        self.assertEqual(t["margin"]["all"], [64,10])
        for k, a in f.items():
            self.assertEqual(a.sum(), 10)
            if k.endswith("_part") or k == "joint":
                self.assertEqual(a[:50].sum(), 7)

    def test_invariant(self):
        z = fixture()
        a, _ = policies(z)
        b, _ = policies({k:v[::-1] for k,v in z.items()})
        for k in a:
            np.testing.assert_array_equal(a[k], b[k][::-1])
        self.assertFalse(np.array_equal(a["random"], a["shift"]))

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            hashes(["x","x"], "random")

    def test_quota_error(self):
        with self.assertRaises(ValueError):
            pick(np.zeros(3), np.arange(3), np.array(["foot"]*3))


class Evidence(unittest.TestCase):
    def test_exact(self):
        x = swaps([1,1,-1,-1],[1,1,0,0])
        self.assertEqual((x["tail"],x["configurations"]), (2,6))
        self.assertEqual(enumerate_swaps([(1,1),(1,1),(-1,0),(-1,0)]), (6,2))

    def test_no_discordance(self):
        self.assertEqual(swaps([0,0],[0,0])["p"], 1)
        self.assertEqual(enumerate_swaps([]), (1,1))

    def test_group_size(self):
        pairs = [(0,-1),(-2,-1),(1,0),(1,0)]
        x = swaps(*zip(*pairs))
        self.assertEqual(enumerate_swaps(pairs), (x["configurations"],x["tail"]))
        with self.assertRaises(ValueError):
            swaps([1,2],[0,1])

    def test_hypergeom(self):
        x = random_ref([(4,2,2)], 2)
        np.testing.assert_allclose(x["prob"], [1/6,4/6,1/6])
        self.assertAlmostEqual(x["ge"], 1/6)

    def test_convolution(self):
        x = random_ref([(2,1,1),(3,2,1)], 1)
        np.testing.assert_allclose(x["prob"], [1/6,1/2,1/3])
        self.assertAlmostEqual(x["mean"], 7/6)

    def test_gate(self):
        for m, s, e, ok in [(2,1,2,True),(3,1,2,False),(1,4,2,False),(1,1,3,False)]:
            self.assertEqual(passes(dict(joint=3, margin=m, shift=s), e), ok)

    def test_empty_retained(self):
        a = np.array([True,False])
        f = dict(joint=a, margin=a, shift=~a)
        r = groups(np.arange(2), a, f, 100)
        self.assertGreater(r["risk"]["joint"]["empty"], 0)
        self.assertEqual(r["risk"]["joint"]["ci"], [0,0])
        self.assertEqual(r["paired"]["margin"]["ci"], [0,0])

    def test_overlap(self):
        flags = dict(joint=np.array([1,1,0],bool), margin=np.array([1,0,1],bool))
        e = np.array([1,1,0],bool)
        r = count(e, flags, np.ones(3,bool))["rows"]["margin"]
        self.assertEqual([r[k] for k in ("shared_errors","joint_only","other_only","missed")],
                         [1,1,0,1])

    def test_direct_and_abstain(self):
        x = dict(base=np.array([574]+[0]*10), fees=np.array([[2]+[0]*10]*11),
                 direct=np.ones((11,3),int))
        x["direct"][1] = [0,1,-1]
        a = np.arange(11)
        r = replay(x, {"joint":a<10}, np.ones(11), (a == 0)|(a == 10), np.array([5,6,7]))["joint"]
        self.assertEqual(r["correct609"], [5,7,7])
        self.assertEqual(r["abstain"], [1,0,0])
        self.assertEqual(r["cost"]["inputs"], 594)
