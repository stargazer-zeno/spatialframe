"""Synthetic MQ24 split, geometry, leakage and score checks.

Run python -B -m unittest discover -s tests -p 'test_mq24*.py' -v.
No actual images, labels, detector or archived model files required.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq24_data import candidates, names, point
from mq24_diagnostics import cancellation, coverage
from mq24_fit import score_fold, splits, train, MODEL
from mq24_geometry import choose, design, exchange, features, mismatches
from mq24_grid import tabulate
from mq24_score import compare, groups, gate, metrics, pairs


def example(i=0, noun="cup", photo=None):
    return dict(name=noun, photo=photo or "img"+str(i), person=i, size=[100, 100],
                side=0, target=i%2, scale=100, obj=[15+60*(i%2), 15, 25+60*(i%2), 25],
                flags=dict(arm=True, fingers=True, both=True, dual=False),
                arms=[dict(wrist=[20, 20], elbow=[11, 28], dense=[[23, 21]]*5),
                      dict(wrist=[80, 30], elbow=[71, 31], dense=[[76, 29]]*5)])


def pose(rtm=False):
    k = [[0, 0, 0] for _ in range(133 if rtm else 136)]
    start = 91 if rtm else 94
    for side, x in enumerate([80, 20]):
        k[9+side] = [x, 20, 2]
        k[7+side] = [x, 60, 2]
        for j in range(6):
            k[start+21*side+j] = [x, 20+j, 2]
    return k


class Geometry(unittest.TestCase):
    def test_casefolded_whole_word(self):
        self.assertEqual(names("Holding a hot dog", {"hot_dog", "dog", "hotdog", "hold"}),
                         {"hot_dog", "dog"})

    def test_visibility(self):
        self.assertIsNone(point([0, 0, 1], 0, (10, 10)))
        self.assertIsNone(point([10, 0, 2], 0, (10, 10)))
        self.assertIsNone(point([float("nan"), 0, 2], 0, (10, 10)))
        self.assertEqual(point([1, 2, 2], 0, (10, 10)), [1, 2])

    def test_bilateral_fallback(self):
        k = pose()
        k[95][2] = 1
        k[8] = k[10]
        arms, a, f, checks = candidates(np.ravel(k), [100, 100], 1)
        self.assertFalse(a or f)
        self.assertEqual(checks["nearer_same"], 2)
        self.assertTrue(all(r["elbow"] is None and not r["dense"] for r in arms))
        v, c = features(arms, [5, 10, 50, 30], 100.)
        self.assertTrue(np.all(v[:, 10:] == 0))
        self.assertEqual(c["forward"], c["center"])
        self.assertEqual(c["mean_hand"], c["center"])

    def test_mapping(self):
        k = np.ravel(pose())
        with self.assertRaises(ValueError):
            candidates(k, [100, 100], 0)
        arms, a, f, _ = candidates(k, [100, 100], 1)
        self.assertTrue(a and f)
        self.assertEqual(arms[0]["wrist"], [20, 20])
        self.assertEqual(len(arms[0]["dense"]), 5)

    def test_rtm_layout(self):
        k = pose(True)
        self.assertEqual(coverage(k, 100, 100, 0)["reordered"], 1)
        self.assertEqual(coverage(k, 100, 100, 1)["both"], 1)
        k[92][2] = .49
        self.assertEqual(coverage(k, 100, 100, 1)["fingers"], 0)
        k[9][2] = .49
        self.assertEqual(coverage(k, 100, 100, 1)["bad_wrist"], 1)

    def test_fixed_ties(self):
        r = example()
        _, c = features(r["arms"], [10, 0, 85, 40], 100)
        self.assertEqual(c["rectangle"], -1)
        self.assertEqual(c["rect_center"], 0)
        self.assertEqual(choose(1e-12), -1)
        with self.assertRaises(ValueError):
            choose(float("nan"))

    def test_slot_equivariance(self):
        r = example()
        a, c = features(r["arms"], r["obj"], r["scale"])
        b, d = features(r["arms"][::-1], r["obj"], r["scale"])
        np.testing.assert_equal(a, b[::-1])
        self.assertTrue(all(d[k] == (-1 if v == -1 else 1-v) for k, v in c.items()))

    def test_axis_reflection_and_scale(self):
        r = example()
        def change(p):
            return [300-3*p[0], 3*p[1]+2]
        a, _ = features(r["arms"], r["obj"], 100)
        b, _ = features([dict(wrist=change(p["wrist"]), elbow=change(p["elbow"]),
                              dense=[change(j) for j in p["dense"]]) for p in r["arms"]],
                        [225, 47, 255, 77], 300)
        np.testing.assert_allclose(a, b, atol=1e-14)

    def test_perturbation_inverse(self):
        arms = example()["arms"]
        for key in ("elbow", "dense"):
            moved = exchange(arms, key)
            self.assertEqual(exchange(moved, key), arms)
            self.assertNotEqual(arms, moved)
            self.assertEqual(moved[0]["wrist"], arms[0]["wrist"])

    def test_wrong_box_pairing(self):
        rows = [example(i, photo="aa" if i < 6 else str(i)) for i in range(10)]
        rows += [example(11, "book")]
        assignment = mismatches(rows, 42)
        self.assertEqual(len(assignment), 8)
        self.assertEqual(set(assignment), set(assignment.values()))
        for i, j in assignment.items():
            self.assertNotEqual(rows[i]["photo"], rows[j]["photo"])
            self.assertEqual(rows[i]["name"], rows[j]["name"])


class Learning(unittest.TestCase):
    def test_purge_shared_photo(self):
        r = [example(1), example(1, "mug"), example(2, "mug"), example(3, "book")]
        cases = {k: (tr, te) for k, tr, te in splits(r, "noun")}
        self.assertEqual(cases["cup"], ([2, 3], [0]))
        self.assertEqual(cases["mug"], ([3], [1, 2]))
        g = groups(r)
        self.assertEqual(g["cup"], g["mug"])
        self.assertNotEqual(g["cup"], g["book"])

    def test_photo_split(self):
        rows = [example(i, noun=n) for i in range(60) for n in ("cup", "book")]
        ix = []
        for _, tr, te in splits(rows, "photo"):
            self.assertFalse({rows[i]["photo"] for i in tr} & {rows[i]["photo"] for i in te})
            ix.extend(te)
        self.assertEqual(sorted(ix), list(range(120)))

    def test_target_not_in_features(self):
        rows = [example(i, str(i//4)) for i in range(12)]
        a = design(rows, 2, True)
        masked = [{k: v for k, v in r.items() if k not in ("target", "side")} for r in rows]
        b = design(masked, 2, True)
        for k in a[0]:
            np.testing.assert_equal(a[0][k], b[0][k])
        self.assertEqual(a[1:], b[1:])

    def test_held_label_not_read(self):
        rows = [example(i, str(i//4)) for i in range(12)]
        x, _, _ = design(rows, 2, False)
        _, fit, test = next(splits(rows, "noun"))
        a = score_fold(rows, x, fit, test)
        for i in test:
            del rows[i]["target"]
        self.assertEqual(a, score_fold(rows, x, fit, test))
        self.assertEqual(set(a[1]), set(MODEL))

    def test_optimizer(self):
        x = np.array([[-1., 0], [1., 0]])
        y = np.array([0, 1])
        a = train(x, y)
        b = train(-x, 1-y)
        self.assertGreater(a["weights"][0], 0)
        self.assertEqual(a["weights"][1], 0)
        np.testing.assert_allclose(a["weights"], b["weights"])
        self.assertLess(a["residual"], 1e-9)

    def test_label_vote_fallback(self):
        rows = [example(i, "mug" if i < 3 else "cup") for i in range(5)]
        x, _, _ = design(rows, 42, False)
        pred, _ = score_fold(rows, x, [0, 1, 2], [3, 4])
        self.assertEqual(pred["noun_vote"], [0, 0])


class Scoring(unittest.TestCase):
    def test_noun_weight_and_tie(self):
        rows = [example(0)]*3 + [example(1, "mug")]
        pred = [{"WAF": 0, "W": 1}]*3+[{"WAF": -1, "W": 1}]
        result = compare(rows, pred, "W", groups(rows))
        self.assertEqual((result["macro_pp"], result["micro_pp"]), (0, 50))
        self.assertEqual(metrics(rows, pred, ["WAF"])["methods"]["WAF"]["ties"], 1)

    def test_gate_uses_simple_rule(self):
        a = dict(macro_pp=4, micro_pp=3, noun=dict(ci=[.1, 10]))
        d = dict(versus={k: dict(a) for k in ("center", "rect_center", "mean_hand", "W")},
                 substitution=dict(versus=a), strata=dict(both=dict(n=0, names=0)))
        self.assertTrue(gate(d, d)["passed"])
        d["versus"]["mean_hand"]["macro_pp"] = 1
        self.assertFalse(gate(d, d)["passed"])

    def test_dual_pair(self):
        rows = [example(i) for i in (0, 1)]
        for r in rows:
            r["person"] = 7
            r["flags"]["dual"] = True
        pred = [{k: 0 for k in ("center", "rect_center", "WA", "W", "WF", "WAF")}]*2
        self.assertEqual(pairs(rows, pred)["both"]["WAF"], 0)

    def test_cancellation(self):
        rows = [example(0)]
        pred = [dict(center=-1, WAF=1, W=0)]
        poses = {0: dict(photo="img0", left=0, pred={"body_bal": 1}, feat={})}
        c = cancellation(rows, pred, poses)
        self.assertEqual(c["WAF"]["cancelled"], 1)
        self.assertEqual(c["center"]["cancelled"], 0)
        self.assertEqual(c["W"]["answer"], 0)

    def test_grid_requires_different_photos(self):
        rows = [dict(example(i), side=i//2) for i in range(4)]
        p = [{k: 0 for k in ("center", "rect_center", "mean_hand", "WA", "W", "WF", "WAF")}]*4
        self.assertEqual(tabulate(rows, p)["balanced"]["WAF"], .5)
        rows[3]["photo"] = rows[0]["photo"]
        self.assertEqual(tabulate(rows, p)["names"], 0)


if __name__ == "__main__":
    unittest.main()
