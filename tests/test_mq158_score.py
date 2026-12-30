"""Tests for the MQ158 independent replay and group-safe scoring.

Run unittest discovery on this file with the existing project CPU environment.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq158_kernel import build
from mq158_replay import matrices, gram_cache
from mq158_score import components, route, Interval
from mq158_review import agree, analyze


class Analysis(unittest.TestCase):
    def test_independent_replay(self):
        x = np.random.default_rng(123).normal(size=(4, 12, 7))
        tr = np.arange(12) % 3 != 0
        primary = build(x, tr)
        other = matrices(gram_cache(x), tr)
        self.assertEqual(set(primary), set(other))
        for k, view in primary.items():
            np.testing.assert_allclose(view, other[k], atol=1e-12, err_msg=k)

    def test_fold_leakage(self):
        # Chain across source (0,1), photo (1,2), question (2,3), photo (3,4).
        rows = [dict(question=q, sha=p) for q, p in zip("abccde", "abbccd")]
        idx = [dict(group=g) for g in "112345"]
        groups = components(rows, idx, [1, 1, 1, 1, 1, 2])
        self.assertEqual(len(set(groups)), 2)
        with self.assertRaisesRegex(ValueError, "crosses folds"):
            components(rows, idx, [1, 1, 2, 1, 1, 2])

    def test_only_branch_and_keep_tie(self):
        out = route(np.array([True, True, False]), np.array([-1, 0, 1]), np.array([1, 1, -1]))
        np.testing.assert_array_equal(out, [-1, 1, -1])

    def test_pair_interval_harm_and_fix(self):
        stats = Interval(np.array([0, 0, 1])).compare(np.array([1, 1, 0]), np.array([0, 1, 1]))
        self.assertEqual(stats["fixed"], 1)
        self.assertEqual(stats["harmed"], 1)
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["ci_pp"], [-100., 50.])

    def test_agreement_keeps_full_when_undecided(self):
        active = np.array([True]*4+[False])
        old = np.array([-1, 1, 1, 1, 1])
        new = np.array([1, -1, 0, 1, -1])
        other = np.array([1, -1, 0, -1, -1])
        np.testing.assert_array_equal(agree(active, new, other), [1, 1, 0, 0, 0])
        hit, stats = analyze(active, old, new, other, np.ones(5),
                             np.array(["hand"]*5), Interval(np.arange(5)))
        np.testing.assert_array_equal(hit, [1, 0, 1, 1, 1])
        self.assertEqual(stats["switched"], 2)
        self.assertEqual(stats["delta"], {"hand": 0})
        self.assertEqual(stats["agree"], {"n": 2, "full_wrong": 1})
        self.assertEqual(stats["other"], {"n": 2, "full_wrong": 0})
