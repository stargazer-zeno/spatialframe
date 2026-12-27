"""Offline synthetic checks for the information and cost models of MQ98.

python -B -m unittest discover -s tests -p 'test_mq98_policy.py' -v
Tests do not require CLEVR, images, network access or model checkpoints.
"""
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq98_extract as extract
import mq98_support as support
import mq98_policy as policy
import mq98_plan as planner
import mq98_check as check
from mq97_input import held


def scene():
    attrs = [("sphere", "large", "red", "metal"), ("cube", "small", "green", "metal"),
             ("sphere", "small", "red", "rubber"), ("cube", "large", "green", "metal")]
    edges = {"left": [list(range(i)) for i in range(4)],
             "right": [list(range(i+1, 4)) for i in range(4)]}
    return attrs, edges


def ops(task="count", first="small"):
    return [("scene", [], None), ("filter_size", [0], first), ("filter_shape", [1], "cube"),
            ("unique", [2], None), ("relate", [3], "left"), ("filter_shape", [4], "sphere"),
            (task, [5], None)]


def chained(direction):
    return ops()[:4]+[("relate", [3], direction), ("filter_shape", [4], "sphere"),
                      ("unique", [5], None), ("relate", [6], "right"), ("count", [7], None)]


class Projection(unittest.TestCase):
    def test_end_operators(self):
        self.assertIsNone(extract.select(ops("query_color")))
        self.assertIsNone(extract.select([("scene", [], None), ("count", [0], None)]))
        self.assertEqual(extract.select(ops())[:3], (4, 3, 0))

    def test_no_terminal_filter(self):
        base = ops()[:5]+[("exist", [4], None)]
        self.assertEqual(extract.select(base)[3], [])

    def test_hiding_upstream_identity(self):
        a, b = chained("left"), chained("right")
        x, order, ties = extract.view(a, *scene())
        self.assertEqual(x, extract.view(b, *scene())[0])
        self.assertEqual(ties, 0)
        self.assertEqual(x[2], 1)
        self.assertEqual(len(x[6]), 2)
        u = extract.resolve(a, *scene(), x, order, "3")
        v = extract.resolve(b, *scene(), x, order, "1")
        self.assertNotEqual(u, v)

    def test_explicit_anchor_attributes(self):
        x, order, ties = extract.view(ops(), *scene())
        self.assertEqual((x[3], x[4], x[5], x[6]), ([0, 2], [0, 1, 1, 2], [1, 3], [1]))
        self.assertEqual(extract.resolve(ops(), *scene(), x, order, "1")[:2], [1, 1])

    def test_no_shape_leak(self):
        a = ops()
        a[2] = ("filter_material", [1], "metal")
        x, order, _ = extract.view(a, *scene())
        self.assertEqual(x[5], list(range(4)))
        self.assertEqual(x[6], [1])
        with self.assertRaisesRegex(ValueError, "official"):
            extract.resolve(a, *scene(), x, order, "3")

    def test_retains_true_anchor_in_pool(self):
        a = chained("left")
        x, order, _ = extract.view(a, *scene())
        label = extract.resolve(a, *scene(), x, order, "3")
        self.assertIn(label[0], x[3])

    def test_reject_non_nested(self):
        attrs, edges = scene()
        edges["left"][3] = [2]
        edges["right"][0].remove(3)
        edges["right"][1].remove(3)
        with self.assertRaisesRegex(ValueError, "non-monotone"):
            extract.view(ops(), attrs, edges)

    def test_empty_pool_safe(self):
        a = ops("exist")
        a[5] = ("filter_shape", [4], "cylinder")
        x, order, _ = extract.view(a, *scene())
        y = extract.resolve(a, *scene(), x, order, "no")
        self.assertEqual(y[1], 0)
        for ids in support.ranges(x, y):
            self.assertTrue(support.properties(x, y, ids, [[]]*4)["resolved"])


class Budget(unittest.TestCase):
    def test_train_only_aggregation(self):
        a = next(i for i in range(50) if not held(i))
        b = next(i for i in range(50) if held(i))
        x = ["count", "right", 1, [1], [0, 1], [0, 1], [0, 1]]
        rows = [([a, 0, "x", 0], x, [1, 1, [1]])]+[([b, 1, "y", 1], x, [0, 0, [0]])]*5
        rows.append(([a, 2, "z", 0], ["exist"]+x[1:], [1, 1, [1]]))
        table, err = policy.fit(rows)
        self.assertEqual(table[policy.cell(x)], {1: 1})
        self.assertEqual(err["count"], 0)

    def test_unseen_cell_uniform(self):
        self.assertEqual(planner.belief("exist", [0, 1, 2], {}).weights, (1, 1, 1))

    def test_equal_within_class(self):
        self.assertEqual(planner.belief("exist", [0, 1, 2], {0: 2, 1: 3}).weights, (3, 2, 2))

    def test_unknown_task_or_order(self):
        for t, ks in [("sum", [2]), ("exist", []), ("count", [3, 2])]:
            with self.assertRaises(ValueError):
                planner.belief(t, ks)

    def test_observation_contract(self):
        tree = planner.plan(planner.belief("exist", [0, 1]), "side", 1, 1, "optimal")
        self.assertEqual(tree.action, ("side", 1))
        with self.assertRaises(ValueError):
            planner.run(tree, lambda *a: 2)
        self.assertEqual(planner.run(tree, lambda *a: False), (0, 1))

    def test_information_design(self):
        b = planner.belief("exist", [0, 0, 1, 2, 2])
        self.assertEqual(planner.plan(b, "side", 1, 0, "optimal").value, 100)
        self.assertEqual(planner.plan(b, "id", 1, 0, "optimal").value, 80)

    def test_tie_breaking(self):
        b = planner.belief("count", [0, 1, 2, 3])
        self.assertEqual(planner.plan(b, "side", 2, 1, "greedy").action, ("side", 1))
        self.assertEqual(planner.plan(b, "side", 2, 1, "greedy_balanced").action, ("side", 2))
        self.assertEqual(planner.plan(b, "side", 2, 1, "optimal").value, 72)

    def test_cost_tie_skips(self):
        b = planner.belief("exist", [0, 1], {0: 18, 1: 0})
        for mode in ("greedy", "optimal"):
            self.assertIsNone(planner.plan(b, "side", 1, 1, mode).action)

    def test_all_fixed(self):
        b = planner.belief("exist", [1, 2, 3])
        for mode in policy.MODES:
            self.assertIsNone(planner.plan(b, "side", 2, 0, mode).action)

    def test_equal_utility_with_different_tie_choices(self):
        b = planner.belief("count", [0, 1, 2, 3])
        greedy = planner.plan(b, "side", 1, 0, "greedy")
        mid = planner.plan(b, "side", 1, 0, "greedy_balanced")
        self.assertNotEqual(mid.action, greedy.action)
        self.assertEqual(mid.value, greedy.value)

    def test_all_small_budgets(self):
        for ks in combinations_with_replacement(range(4), 5):
            for task in ("count", "exist"):
                for hist in (None, {0: 1, 1: 2, 2: 5, 3: 9}):
                    b = planner.belief(task, ks, hist)
                    for api in policy.INTERFACES:
                        for price in policy.COSTS:
                            for cap in (0, 1, 2):
                                opt = planner.plan(b, api, cap, price, "optimal")
                                bound, m = check.oracle(api, ks, b.answers, b.weights, price, cap)
                                self.assertAlmostEqual(bound, opt.value/(20*sum(b.weights)))
                                for j in range(len(ks)):
                                    self.assertEqual(planner.replay(opt, b, j), m[j])

    def test_valid_threshold_actions(self):
        self.assertEqual(list(planner.split_options((1, 1, 4), (0, 1, 2), "side")),
                         [(("side", 2), (2,), (0, 1))])

    def test_bootstrap(self):
        ci = policy.intervals(np.zeros((3, 2)))
        np.testing.assert_array_equal(ci, np.zeros((2, 2)))
