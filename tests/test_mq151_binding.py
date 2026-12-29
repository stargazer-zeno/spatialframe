"""Run test_mq151_binding via unittest. Toy geometry exercises isolation and credit."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq151_data as data
import mq151_rank as rank
import mq151_stats as stats


def toy():
    x = dict(base=[0, -1], w5=[0, -1], votes=[-1, -1, 1], scores=[.9, .8, .6],
             hands=[[0., 0., 4., 4.], [20., 1., 25., 6.]],
             boxes=[[4., 0., 10., 5.], [2., 3., 7., 7.], [16., 5., 23., 9.]])
    r = dict(valid=[-1], overlap=[.2, .6, .1], alt=[False]*3, fold=0, group=1)
    return x, r


class TestBinding(unittest.TestCase):
    def test_cluster_is_not_instance_truth(self):
        target, a, b = [0, 0, 10, 10], [3, 0, 13, 10], [6, 0, 16, 10]
        self.assertTrue(data.different(b, target, [target, b]))
        self.assertFalse(data.different(b, target, [target, b, a]))
        self.assertFalse(data.different([20, 0, 23, 1], target, [target, b]))
        self.assertFalse(data.different(target, target, [target, target]))

    def test_binary_boundaries(self):
        _, r = toy()
        r["overlap"][0] = .5
        self.assertEqual(stats.hit(r, [0, 1]), (True, False, False))
        self.assertEqual(stats.hit(r, [0, 0], -1), (True, True, True))
        self.assertEqual(stats.hit(r, [None, -1]), (False, True, False))

    def test_no_reuse_of_contact_vote(self):
        x, _ = toy()
        x["votes"][0] = 1
        self.assertEqual(rank.options(x, "same"), [(0, -1), (1, -1)])
        self.assertIn((0, 1), rank.options(x, "auto"))
        self.assertEqual(set(rank.options(x, "fixed")), {(0, 1), (0, -1)})

    def test_invariance_to_units_and_reflection(self):
        x, _ = toy()
        a = rank.design(x)[1]
        for field in ("hands", "boxes"):
            x[field] = [[100-2*x1, 2*y, 100-2*x0, 2*y1] for x0, y, x1, y1 in x[field]]
        np.testing.assert_allclose(rank.design(x)[1], a)

    def test_slot_permutation(self):
        x, _ = toy()
        acts, a = rank.design(x)
        x["hands"].reverse()
        x["votes"] = [-s for s in x["votes"]]
        x["base"][1] = 1
        moves, b = rank.design(x)
        for v, (j, s) in zip(a, acts):
            np.testing.assert_allclose(v, b[moves.index((j, -s))])

    def test_same_hand_and_joint_preferences(self):
        x, r = toy()
        g = rank.preferences(x, r)
        self.assertEqual([len(g[k]) for k in ("object", "joint", "within")], [1, 5, 1])
        r["valid"] = []
        g = rank.preferences(x, r)
        self.assertEqual([len(g[k]) for k in ("object", "joint", "within")], [1, 0, 0])

    def test_fold_holdout(self):
        x, r = toy()
        test = deepcopy(r)
        state = rank.fit([x, x], [r, test], [0])
        test["overlap"] = [1, 1, 0]
        self.assertEqual(rank.fit([x, x], [r, test], [0]), state)
        self.assertEqual(rank.decide(x, state)["S"], [1, -1])

    def test_no_training_when_no_contrast(self):
        with self.assertRaisesRegex(ValueError, "preferences"):
            rank.solve([], [])
        np.testing.assert_array_equal(rank.solve([[0, 0]], [1]), [0., 0.])

    def test_no_geometry_fallback(self):
        x, _ = toy()
        x.update(hands=[], votes=[0]*3, base=[0, 0], w5=[0, 0])
        for action in rank.decide(x, {}).values():
            self.assertEqual(action, [0, 0])

    def test_capped_by_own_cost_fields(self):
        d = np.zeros((3, 11), int)
        d[0, 1] = d[1, 4] = d[2, 9] = 1
        z = dict(cost_Full=np.zeros_like(d), cost_D=d)
        np.testing.assert_array_equal(rank.budget(z, "D"), [[0, 1, 1], [1, 1, 0], [0, 0, 0]])

    def test_missing_questions_and_pair(self):
        x, r = toy()
        ans = rank.decide(x, rank.fit([x], [r], [0]))
        tab = stats.panel([x], [r, {"group": 1}], [ans], pairs=[[0, 1]])
        self.assertEqual(tab["n"], 2)
        self.assertEqual(tab["ceiling"]["same"], 1)
        self.assertEqual(tab["paired"]["ceiling"]["same"], 0)

    def test_aggregate_confusion(self):
        result = stats.contrast([1, 0, 1], [0, 1, 0], [3, 3, 3])
        self.assertEqual((result["gain"], result["harm"], result["net"]), (2, 1, 1))
        self.assertEqual(result["ci"], [33.3333, 33.3333])
