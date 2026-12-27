"""Synthetic MQ88 checks for disjointness, paired controls, fold isolation and verification.

python -B -m unittest discover -s tests -p 'test_mq88_binding.py' -v
"""
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from mq88_data import clean, unique_classes, sign
from mq88_audit import screening, score, predictions
from mq88_match import subsets, maximum, possible, first_each, clip
from mq88_shapes import select, level, changes
from mq88_check import packing, build, components


def item(i, g, fold=0, person=None, token=None):
    person = person or "p"+str(i)
    return dict(person=person, video=person+"-vid", clip=str(token or i), file=str(i),
                local=False, visible=True, unique=True, clean=True, fold=fold,
                gold=[g, -g], near=[-1, -1], horizontal=[-1, -1], box=[-g, g], mask=[g, -g],
                classes=[1, 2], hands=[[0., 0.], [10., 0.]], order=0, xorder=1,
                targets=[dict(name="a", point=[1., 2.], side=int(g > 0)),
                         dict(name="b", point=[2., 2.], side=int(g < 0))])


class Eligibility(unittest.TestCase):
    def test_word_boundaries(self):
        for token in ("Right_hand", "a glove", "gloves", "LEFT-bag"):
            self.assertFalse(clean(token))
        self.assertTrue(clean("bright handle"))

    def test_class_collisions(self):
        self.assertTrue(unique_classes([1, 3], Counter([1, 2, 3])))
        for ids in ([1, 2], [1, 1], [1, None], [1, 300], [1, -1]):
            self.assertFalse(unique_classes(ids, Counter([1, 2, 2, None, 300, -1])))

    def test_sequential(self):
        r = [item(i, 1) for i in range(4)]
        for i, tag in enumerate(("visible", "unique", "clean")):
            r[i][tag] = False
        r[1]["local"] = r[3]["local"] = True
        stages = screening(r)
        self.assertEqual(stages["unique"], [2, 3])
        self.assertEqual(stages["clean"], [3])
        self.assertEqual(stages["local_dual"], [1, 3])
        self.assertEqual(stages["local_clean"], [3])

    def test_identity_and_missing_class(self):
        rows = [item(0, -1), item(1, 1), item(2, -1)]
        rows[1]["classes"][1] = 3
        self.assertEqual(possible(rows, range(3)), [])
        rows[1]["classes"][1] = 2
        rows[1]["targets"][0]["name"] = "c"
        self.assertEqual(possible(rows, range(3)), [])


class Matching(unittest.TestCase):
    def test_pairing_within_folds(self):
        items = [item(0, -1), item(1, 1), item(2, 1, 1), item(3, 1, person="p0")]
        sets = subsets(items, possible(items, range(4)))
        self.assertEqual(sets["strict"], [(0, 1)])
        self.assertEqual(sets["within"], [(0, 3)])
        self.assertEqual({k: set(v) for k, v in sets.items()}, build(items)[0])
        self.assertEqual(build(items)[1], [1, 1, 0, 0])

    def test_attributes(self):
        for attr, value, excluded in (("order", 1, "fixed"), ("xorder", -1, "fixed"),
                                      ("near", [-1, 1], "strict")):
            rows = [item(0, -1), item(1, 1)]
            rows[0][attr] = value
            s = subsets(rows, [(0, 1)])
            self.assertEqual(len(s["fold"]), 1)
            self.assertFalse(s[excluded])

    def test_same_clip_opposite_labels(self):
        items = [item(0, -1, token=3), item(1, 1, person="p0", token=3)]
        self.assertEqual(maximum(items, [(0, 1)], clip), [])
        self.assertEqual(packing([(0, 1)], ["x", "x"]), 0)

    def test_blossom_and_parallel(self):
        rows = [item(i, 1) for i in range(6)]
        # A triangle with three leaves. Greedily taking an internal edge loses a pair.
        edges = [(0, 1), (1, 2), (2, 0), (1, 0), (0, 3), (1, 4), (2, 5)]
        self.assertEqual(packing(edges, list(range(6))), 3)
        self.assertEqual(set(maximum(rows, edges, clip)), set(edges[-3:]))

    def test_initial_interface(self):
        rows = [item(0, -1), item(1, 1), item(2, -1, 2), item(3, 1, 2)]
        self.assertEqual(first_each(rows, [(2, 3), (0, 1)]), [(0, 1), (2, 3)])
        with self.assertRaises(ValueError):
            first_each(rows, [(0, 3)])

    def test_groups_are_not_people(self):
        r = [item(i, 1, person=p) for i, p in enumerate("abbcde")]
        c = components(r, [(0, 1), (2, 3), (4, 5)])
        self.assertEqual(c["participant_components"], [2, 1])
        self.assertEqual(c["drop_one"], [1, 2])


class Controls(unittest.TestCase):
    def test_no_held_votes(self):
        rows = [item(0, -1), item(1, 1), item(2, -1, 1)]
        p = predictions(rows)
        self.assertEqual(p[2]["noun"], [0, 0])
        self.assertEqual(p[0]["noun"], p[1]["noun"])
        self.assertEqual(p[1]["noun"], [-1, 1])

    def test_cross_counts(self):
        rows = [item(0, -1), item(1, 1), item(2, -1, 1)]
        counts = score(rows, predictions(rows), [0, 1], [(0, 1)])
        self.assertEqual(counts["noun"], dict(hits=2, both=1, ties=0, four=0))
        self.assertEqual(counts["near"]["both"], 0)
        self.assertEqual(counts["joint"]["four"], 0)
        self.assertEqual(counts["mask"]["four"], 1)
        self.assertFalse(score(rows, {}, [], []))

    def test_ties_and_shape(self):
        self.assertEqual(sign(1e-11), 0)
        self.assertEqual(select([.2, .2], -1), -1)
        self.assertEqual(select([.2, .3], -1), 1)
        self.assertEqual(select([0, 0], 0), 0)

    def test_group_changes(self):
        a = level([1, 1, 1, 1, 0, 1, 0, 1])
        b = level([1, 1, 1, 0, 1, 1, 1, 1])
        self.assertEqual(changes(a["1"], b["1"]), [2, 1])
        self.assertEqual(changes(a["4"], b["4"]), [1, 1])
        with self.assertRaises(ValueError):
            level([0, 1])

    def test_additive_shortcut(self):
        for a, b, x, y in product(range(-2, 3), repeat=4):
            self.assertFalse(a+x < 0 < a+y and b+y < 0 < b+x)


if __name__ == "__main__":
    unittest.main()
