"""Offline regression tests for the MQ156 geometry, linkage and sensitivity audit.

python -B -m unittest discover -s tests -p 'test_mq156*.py' -v
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq156_geometry import assess, geometry, outcome, relation
from mq156_pairs import (counted, filter_pair, index, keys, limits, normalized_id, proxy,
                         sensitivity)
from mq156_filters import summarize
from mq156_recount import check, summary

SIZE = [120, 90]
P = [[0, 0, 50, 80], [65, 5, 120, 86]]
O = [[1, 7, 10, 18], [87, 3, 96, 14]]


def example(slot):
    return dict(photo="image", size=SIZE, name="cup", box=P[slot], obj=O[slot], person=slot,
                side=0, hands=[[1, 1], [50, 2]], state="both")


class OrderTests(unittest.TestCase):
    def test_given_box_order_is_not_the_ref(self):
        predictions = geometry(P, O, SIZE)
        base = assess(P, O, predictions, O)
        reverse = assess(P, O, predictions, O[::-1])
        self.assertEqual(base["order"], "direct")
        self.assertTrue(reverse["hard"])
        self.assertTrue(reverse["missed_by_all"])
        self.assertFalse(reverse["conflict"])

    def test_two_independent_permutations(self):
        for people, targets in ((P, O), (P[::-1], O[::-1])):
            for objects in (O, O[::-1]):
                r = assess(people, objects, geometry(people, objects, SIZE), targets)
                self.assertEqual(set(r["methods"].values()), {"correct"})

    def test_ties_are_not_swaps(self):
        targets = [O[0], [1, 50, 10, 60]]
        self.assertEqual(relation(P, targets), "tie")
        r = assess(P, targets, geometry(P, targets, SIZE), targets)
        self.assertEqual(r["methods"]["horizontal"], "abstain")
        self.assertFalse(r["conflict"])

    def test_reuse_never_counts_as_swap(self):
        self.assertEqual(outcome([0, 0], [1, 0]), "reuse")
        self.assertEqual(outcome([None, 1], [0, 1]), "abstain")
        self.assertEqual(outcome([1, 0], [0, 1]), "swap")

    def test_duplicate_boxes(self):
        with self.assertRaisesRegex(ValueError, "distinct valid"):
            geometry(P, [O[0], O[0]], SIZE)

    def test_non_bijective_targets(self):
        with self.assertRaisesRegex(ValueError, "bijection"):
            assess(P, O, geometry(P, O, SIZE), [O[0], O[0]])

    def test_disagreement_need_not_mean_hard(self):
        objects = [[5, 4, 12, 14], [30, 4, 42, 14]]
        r = assess(P, objects, geometry(P, objects, SIZE), objects)
        self.assertTrue(r["conflict"])
        self.assertFalse(r["hard"])


class ProxyTests(unittest.TestCase):
    def test_exact_linkage(self):
        a, b = example(0), example(1)
        lookup, _ = index([a, b])
        v = dict(file="image", size=SIZE, people=P, noun="cup")
        g, pairs = keys(v, O)
        self.assertEqual(proxy([lookup[g, p, o] for p, o in pairs])["side"], "same")
        g, pairs = keys(v, O[::-1])
        self.assertEqual(proxy([lookup[g, p, o] for p, o in pairs])["side"], "missing")

    def test_person_cannot_be_used_twice(self):
        a, b = example(0), example(1)
        b["person"] = a["person"]
        self.assertEqual(proxy([[a], [b]])["side"], "ambiguous")
        self.assertEqual(filter_pair(a, b, set(), "eligible"), "same_person")

    def test_duplicate_or_missing_label(self):
        a, b = example(0), example(1)
        self.assertEqual(proxy([[a, a], [b]])["side"], "ambiguous")
        self.assertEqual(proxy([[a], []])["side"], "missing")

    def test_points_separate_from_side(self):
        a, b = example(0), example(1)
        b.update(side=1, state="left", hands=[[2, 4], None])
        p = proxy([[a], [b]])
        self.assertEqual(p["side"], "different")
        self.assertFalse(p["target_points"])
        self.assertFalse(p["four_points"])

    def test_unmatched_group(self):
        a, b = example(0), example(1)
        links = {(tuple(r["box"]), tuple(r["obj"])) for r in (a, b)}
        self.assertEqual(filter_pair(a, b, links, "owner_unclear"), "owner_unclear")
        self.assertEqual(filter_pair(a, b, set(), "eligible"), "not_linked")
        self.assertEqual(filter_pair(a, b, links, "eligible"), "strict")

    def test_box_overlap_and_coordinate_shift(self):
        a, b = example(0), example(1)
        b["obj"] = [5, 8, 18, 15]
        self.assertEqual(filter_pair(a, b, set(), "eligible"), "intersecting")
        def shift(r):
            x, y, u, v = r["obj"]
            return dict(r, obj=[x-1, y-1, u, v])
        self.assertEqual(normalized_id(a, b, 0), normalized_id(shift(b), shift(a), 1))


class ReviewTests(unittest.TestCase):
    def test_records_not_photos(self):
        self.assertEqual(counted([dict(file="a")]*3), dict(photos=1, pairs=3))
        rows = [("a", "reverse", False), ("a", "tie", False)]
        self.assertEqual(summary(rows)["both_disagree_photos"], 1)

    def test_recount_uses_holder_association(self):
        a, b = example(0), example(1)
        a["obj"], b["obj"] = b["obj"], a["obj"]
        self.assertEqual(check(a, b), ("reverse", False))
        self.assertEqual(summarize([(a, b)])["both_disagree"], 1)

    def test_bound(self):
        self.assertEqual(limits(0), 1.)
        self.assertEqual(limits(5), .0625)
        self.assertEqual(limits(6), .03125)

    def test_offset_compares_only_shared_pairs(self):
        row = dict(order="tie", hard=True, missed_by_all=True, conflict=False)
        stats = sensitivity({1: row, 2: row}, {2: dict(row, order="reverse"), 3: row})
        self.assertEqual([stats[k] for k in ("shared", "added", "removed", "order_changed")],
                         [1, 1, 1, 1])
