"""MQ96 synthetic tests for split isolation, set integrity and rule controls.

Run python -B -m unittest discover -s tests -p 'test_mq96_sets.py' -v.
"""
from collections import Counter
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq96_input as inp
import mq96_blind as blind
import mq96_targets as targets
import mq96_stats as stats
import mq96_check as check
import mq96_stress as stress


def row(s, ref=0):
    return [ref, 0, *inp.features(s)]


class SplitTest(unittest.TestCase):
    def test_blind_and_split_guards(self):
        r = dict(split="train", image_id=4, ref_id=1, sentences=[dict(sent_id=2, sent="cat")])
        self.assertEqual(inp.blind_rows([r])[4][0][2], inp.key("cat"))
        with self.assertRaisesRegex(ValueError, "overlap"):
            inp.blind_rows([r, dict(split="val", image_id=4)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            inp.blind_rows([r, r])

    def test_lexicon(self):
        self.assertEqual(row("NearLEFT next to me")[4:7], [1, 0, ""])
        self.assertEqual(row("leftMOST tWO. Behind")[4:8], [1, 1, "l", "0/2/1"])
        self.assertFalse(row("on the road in a town")[4])

    def test_no_pairs_of_duplicates(self):
        a, b, c = row("left."), row("Left"), row("Right", 2)
        pairs = list(blind.groups([a, b, c], {a[2]}))
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 2), (1, 2)])
        self.assertEqual(pairs[0][2], ["all", "spatial", "horizontal", "cross_ref"])

    def test_train_only(self):
        fit = next(i for i in range(50) if not inp.held(i))
        hold = next(i for i in range(50) if inp.held(i))
        rows = {fit: [row("cat")], hold: [row("dog")]*4}
        labels = {fit: ([], [{1}]), hold: ([], [set()]*4)}
        self.assertEqual(stats.fit_counts(rows, labels), ({"0/-/0": 1}, 1))
        self.assertEqual(blind.vocabulary(rows), {inp.key("cat")})

    def test_no_target(self):
        for val in [-1, [-1], []]:
            c = Counter()
            self.assertEqual(targets.annotation(dict(ann_id=val, no_target=True), {}, c), ())
            self.assertFalse(c["flag_disagreement"])

    def test_invalid(self):
        c = Counter()
        targets.annotation(dict(ann_id=[4, 4, -1], no_target=True), {}, c)
        for field in ("duplicate", "mixed", "outside_image", "flag_disagreement"):
            self.assertEqual(c[field], 1)

    def test_duplicate_text_conflict(self):
        rows = {2: [row("man"), row("man", 1)]}
        src = [dict(image_id=2, split="train", sentences=[{}], ref_id=i,
                    ann_id=i, category_id=4, no_target=False) for i in (1, 2)]
        raw = dict(categories=[dict(id=4, name="person")], annotations=[
            dict(id=i, image_id=2, category_id=4, bbox=[1, 1, 2, 2]) for i in (1, 2)])
        audit, _, ys, _ = targets.build(rows, src, raw)
        self.assertEqual(audit["hold" if inp.held(2) else "fit"]["ambiguous_rows"], 2)
        self.assertEqual(ys[2], [(1,), (2,)])


class ScoringTest(unittest.TestCase):
    def setUp(self):
        self.lex = stats.lexicon({1: "person", 2: "cat"})
        self.boxes = [[4, 1, 1, 2, 4, 6], [3, 1, 8, 2, 1, 4], [5, 2, 10, 2, 10, 6]]

    def test_six_categories(self):
        for t, (a, b) in enumerate([(0, 0), (0, 1), (1, 1), (1, 2), (1, 3), (3, 5)]):
            u, v = [{k for k in range(3) if n & (1 << k)} for n in (a, b)]
            self.assertEqual(stats.kind(u, v), t)
            self.assertEqual(check.transition(b, a), stats.TYPES[t])

    def test_same_class(self):
        z = stats.feats({1, 2}, {2, 3}, {1: 5, 2: 5, 3: 8}, False,
                        {"left"}, {"right"}, False, (False,)*7, (True,)*7)
        result = dict(zip(stats.FIELDS, z))
        self.assertTrue(result["same_category_change"])
        self.assertEqual((result["kept"], result["added"], result["removed"]), (1, 1, 1))

    def test_contain(self):
        r = stress.flags({1}, {1, 2})
        self.assertTrue(r["shared_one"])
        self.assertFalse(r["shared_many"])
        self.assertFalse(stress.flags({1}, {2})["shared"])
        self.assertTrue(stress.flags({1, 2}, {2, 3})["equal_shared"])

    def test_majority(self):
        self.assertEqual(stats.majority({3: 2, 1: 2, 0: 1}), 1)

    def test_candidate_rules(self):
        self.assertEqual(stats.pick(row("right guy"), self.boxes, self.lex), ({3, 4}, {4}, {3}))
        self.assertEqual(stats.pick(row("xyz"), self.boxes, self.lex), ({3, 4, 5}, {5}, {5}))
        self.assertEqual(stats.pick(row("left cats"), self.boxes, self.lex)[0], {5})

    def test_size(self):
        self.assertEqual(stress.sized(row("right men"), self.boxes, self.lex, 2), {3, 4})
        self.assertEqual(stress.sized(row("person"), self.boxes, self.lex, 0), set())

    def test_order(self):
        a = [[9, 1, 0, 0, 2, 2], [1, 1, 0, 0, 2, 2]]
        self.assertEqual(stats.pick(row("guy"), a, self.lex)[1], {1})
        self.assertEqual(stats.pick(row("guy"), a[::-1], self.lex)[1], {1})

    def test_ref_and_image_weighting(self):
        p = stats.Panel()
        a = np.zeros((3, len(stats.FIELDS)))
        a[2, 0] = 1
        p.add(a, [(1, 1), (1, 1), (2, 2)])
        p.add(a[2:], [(1, 1)])
        r = p.report()
        self.assertAlmostEqual(r["macro"]["empty_both"], 2/3)
        self.assertEqual(r["macro_refs"]["empty_both"], .75)

    def test_edits(self):
        for s, t, e in [("cat left", "cat right", "reverse"), ("cat", "cat left", "insert"),
                        ("cat left", "dog right", None), ("cat", "cat toy", None)]:
            self.assertEqual(check.edit(row(s)[3], row(t)[3]), e)

    def test_assignment_cancels_shared_object(self):
        for x in (-100., -.3, 42.):
            a, b = {0}, {0, 1}
            p, q = [x, 3.], [1., 4.]
            margin = sum(p[i]-q[i] for i in a) + sum(q[i]-p[i] for i in b)
            self.assertTrue(math.isclose(margin, q[1]-p[1]))
