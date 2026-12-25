"""MQ14 synthetic-only scoring checks. Run unittest discover -s tests -p test_mq14_stats.py."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq14_stats import summarize, _Clusters


def fixture():
    """Compute the interventions by physical camera, independent of slots()."""
    n = 3
    bg = np.array([[2,0,3,1], [0,2,1,3], [3,2,1,0]])
    single = np.repeat(np.eye(4)[bg][:,:,None,:], 4, axis=2)
    scores, y, methods = {}, {}, {}
    for variant in ("full", "roll", "swap"):
        cams = [[0,1,2,3]] * n
        if variant == "swap":
            cams = [[0,3,2,1], [2,1,0,3], [0,3,2,1]]
        target = np.empty((n,8), dtype=int)
        back = np.empty_like(target)
        masked = np.zeros((4,n,8,4))
        for i, display in enumerate(cams):
            for j, v in enumerate(display):
                for side, step in enumerate((-1, 1)):
                    t = 2*j + side
                    # For a left question at front, the right camera supplies
                    # the correct background, including when displayed second.
                    e, d, o = (v+step)%4, (v-step)%4, (v+2)%4
                    target[i,t], back[i,t] = bg[i,e], bg[i,v]
                    for a, physical in enumerate(display):
                        margin = {v:-3, e:1, d:3+side, o:2}[physical]
                        # Every correct logit is equal. Only contrasts with
                        # the corresponding physical background carry signal.
                        masked[a,i,t,bg[i,e]] = 10.
                        masked[a,i,t,bg[i,v]] = 10.-margin
        y[variant] = target
        scores[variant] = np.eye(4)[back]
        methods[variant] = dict(direct=scores[variant], route=np.eye(4)[target],
                                reverse=np.zeros((n,8,4)))
        for prefix in (["gray","donor"] if variant=="full" else [variant]):
            for a in range(4):
                key = prefix + str(a)
                y[key] = target.copy()
                scores[key] = masked[a] * (3. if prefix=="donor" else 1.)
    for key in ("clear", "allgray"):
        y[key] = y["full"].copy()
        scores[key] = np.zeros((n,8,4))
    methods["full"]["clear"] = scores["clear"]
    return scores, y, [0,0,1], methods, single


class PairedStats(unittest.TestCase):
    def test_physical_camera_and_margin_sign(self):
        result = summarize(*fixture())
        json.dumps(result, allow_nan=False)
        for mode, scale in (("gray",1),("donor",3),("swap",1),("roll",1)):
            r = result["evidence"][mode]
            self.assertEqual(r["mean"], 2.5*scale)
            self.assertEqual(r["ci"], [2.5*scale]*2)
            self.assertEqual(r["left"]["mean"], 2*scale)
            self.assertEqual(r["right"]["mean"], 3*scale)
            self.assertEqual(result["query"][mode]["mean"], -5*scale)
            roles = result["roles"][mode]
            self.assertEqual(roles["q"]["background"], 24)
            self.assertEqual(roles["d"]["correct"], 24)
            self.assertEqual(roles["e"]["margin"], scale)
        self.assertEqual(result["arms"]["swap"]["background"], 24)
        self.assertEqual(result["arms"]["allgray"]["unresolved"], 24)

    def test_method_counts_and_tied_transitions(self):
        report = summarize(*fixture())
        m = report["methods"]["full"]["route"]
        self.assertEqual((m["eight"],m["two_sides"],m["cluster_acc"]), (3,12,1.))
        self.assertEqual(report["swap"]["route"]["change"]["both"], 12)
        self.assertEqual(report["swap"]["route"]["stable"]["both"], 12)
        self.assertEqual(report["roll"]["route"]["same_semantic"], 24)
        self.assertEqual(report["roll"]["reverse"]["same_semantic"], 0)
        self.assertEqual(report["swap"]["reverse"]["stable"]["both_valid"], 0)
        self.assertEqual(report["methods"]["full"]["reverse"]["same_both_sides"], 0)
        self.assertEqual(report["route_vs"]["full"]["clear"]["route_only"], 24)
        self.assertEqual(report["route_vs"]["full"]["direct"]["ci_pp"], [100.,100.])

    def test_cluster_weight_and_resampling(self):
        scores, y, cluster, methods, single = fixture()
        route = methods["full"]["route"]
        direct = methods["full"]["direct"].copy()
        direct[2] = route[2]
        route[2] = 0
        methods["full"]["direct"] = direct
        out = summarize(scores, y, cluster, methods, single)
        self.assertEqual(out["methods"]["full"]["route"]["cluster_acc"], .5)
        diff = out["route_vs"]["full"]["direct"]
        self.assertEqual((diff["route_only"],diff["baseline_only"]), (16,8))
        self.assertEqual(diff["mean"], 0.)
        self.assertEqual(diff["ci"], [-1.,1.])
        x = _Clusters([0,1,0,2,2],5)
        v = np.array([[0,0],[1,3],[1,1],[0,-1],[-1,-2]])
        got = x.paired(v)
        rng = np.random.default_rng(20261225)
        samples = rng.choice([.5,2.,-1.], size=(10000,3)).mean(1)
        np.testing.assert_equal(got["ci"], np.percentile(samples,[2.5,97.5]))
        self.assertEqual(got["mean"], .5)

    def test_single_view_rotation_ties(self):
        data = fixture()
        data[-1][0,0,0,:] = 0.
        data[-1][1,2,:,:] = 0.
        s = summarize(*data)["single"]
        self.assertEqual(s["rotations"][0]["correct"], 10)
        self.assertEqual(s["rotations"][1]["correct"], 11)
        self.assertEqual(s["mean"]["correct"], 11)
        self.assertEqual(s["mean"]["four"], 2)
        self.assertEqual((s["stable"], s["all_rotations_correct"]), (10,10))

    def test_invalid_inputs(self):
        data = fixture()
        data[0]["gray2"][2,1,0] = np.nan
        with self.assertRaises(ValueError):
            summarize(*data)
        data = fixture()
        data[1]["swap1"][0,2] = (data[1]["swap1"][0,2]+1)%4
        with self.assertRaises(ValueError):
            summarize(*data)
        with self.assertRaises(ValueError):
            _Clusters([0,2,2],3)
