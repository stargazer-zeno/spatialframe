"""Exhaustive finite checks for the MQ97 symbolic decision rule.

Run python -B -m unittest discover -s tests -p 'test_mq97_bounds.py' -v.
Uses mathematical sets, no image or question records.
"""
from itertools import combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq97_bounds import decide


def subsets(objects):
    return [frozenset(x) for k in range(len(objects)+1) for x in combinations(objects, k)]


class Tests(unittest.TestCase):
    def test_empty_domain_and_empty_match(self):
        self.assertEqual(decide([1], [], "count").status, "conflict")
        self.assertIs(decide([1], [set()], "exist").value, False)
        self.assertEqual(decide([1], [set()], "unique").status, "conflict")

    def test_count_vs_existence(self):
        sides = [{2}, {2, 5, 8}]
        self.assertIs(decide([2, 5, 8], sides, "exist").value, True)
        self.assertEqual(decide([2, 5, 8], sides, "count").status, "ambiguous")
        self.assertEqual(decide([2, 5, 8], sides, "unique").value, 2)

    def test_distinct_equal_counts(self):
        self.assertEqual(decide([0, 1], [{0}, {1}], "count").value, 1)
        self.assertEqual(decide([0, 1], [{0}, {1}], "unique").status, "ambiguous")
        self.assertEqual(decide([0, 1], [{0}, {0}], "unique").value, 0)

    def test_all_small_families(self):
        pools = subsets([0, 1, 2])
        checked = 0
        for family in subsets(pools)[1:]:
            every_pool_agrees = True
            for pool in pools:
                selections = [pool & s for s in family]
                reference = {"unique": {x for s in selections if len(s) == 1 for x in s},
                             "count": set(map(len, selections)), "exist": set(map(bool, selections))}
                every_pool_agrees &= len(reference["unique"]) <= 1
                for task, options in reference.items():
                    r = decide(pool, family, task)
                    expected = ("conflict" if not options else
                                "resolved" if len(options) == 1 else "ambiguous")
                    self.assertEqual(r.status, expected)
                    self.assertEqual(r.value, next(iter(options)) if len(options) == 1 else None)
                    self.assertEqual((r.low, r.high), (min(reference["count"]), max(reference["count"])))
                    checked += 1
            nested = all(a <= b or b <= a for a in family for b in family)
            self.assertEqual(every_pool_agrees, nested)
        self.assertEqual(checked, 6120)
