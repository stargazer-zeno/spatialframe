"""Synthetic invariants for the MQ74 audits. Run unittest discover -s tests -p 'test_mq74*.py'."""
from collections import Counter
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq74_cells import cells, distinct
from mq74_stress import certify, delta
from mq74_evidence import counterfactual
from mq74_photos import clusters
from mq74_contact import links, xyxy, center, align


class Support(unittest.TestCase):
    def test_augmenting_path(self):
        slots = {1: {"a", "b"}, 2: {"b", "c"}, 3: {"a", "b"}}
        self.assertEqual(len(distinct(slots)), 3)

    def test_different_photos(self):
        rows = [(i//2, i, "x", i//2, i%2) for i in range(4)]
        z = cells(rows)
        self.assertEqual(z["four"], 1)
        self.assertEqual(z["four_distinct"], 0)
        self.assertEqual(z["quartets_lower"], 0)

    def test_names_compete(self):
        rows = [(i if k == "a" or i == 0 else 4+i, 0, k, i//2, i%2)
                for k in ("a", "b") for i in range(4)]
        z = cells(rows)
        self.assertEqual((z["four_distinct"], z["simultaneous_slots"]), (2, 7))

    def test_owner(self):
        rows = [(0, 0, "a", 0, 0), (0, 1, "b", 1, 0)]
        self.assertEqual(cells(rows)["dual_people"], 0)
        self.assertEqual(cells(rows+[(0, 0, "b", 1, 0)])["dual_people"], 1)

    def test_flip_bound_exhaustive(self):
        a = np.array([0, 0, 1, 0, 0, 1])
        h = np.array([0, 1, 1, 0, 1, 1])
        y = np.array([0, 0, 0, 0, 1, 1])
        left = np.array([0, 1, 0, 1, 1, 0])
        strict = np.array([True, False]*3)
        rec = counterfactual(a, h, y, left, strict)
        for key in ("1", "5", "10", "outside_strict"):
            outcomes = []
            for bits in itertools.product([0, 1], repeat=len(a)):
                flip = np.array(bits)
                if key == "outside_strict":
                    if flip[strict].any():
                        continue
                elif flip.sum() > int(key):
                    continue
                x = left ^ flip
                outcomes.append(int(sum((h != x) & (a != (x ^ y)))))
            self.assertEqual(rec["bounds"][key], [min(outcomes), max(outcomes)])
        self.assertEqual(rec["fix_action"]["harm"], rec["both_wrong"])

    def test_common_ambiguity(self):
        rows = [dict(side=i, left=j, action=k, pose=0, identity=1)
                for i, j, k in itertools.product([0, 1], repeat=3)]
        z = certify(rows, [False]*len(rows))
        for k in (1, 5, 8):
            scores = [sum(delta(r, r["left"] ^ flip) for r, flip in zip(rows, m))
                      for m in itertools.product([0, 1], repeat=8) if sum(m) <= k]
            self.assertEqual(z["ranges"][str(k)], [min(scores), max(scores)])

    def test_close_pairs_chain(self):
        rows = [dict(block=k, group=i, sha=i, raw=i, size=[2, 3], bits=b)
                for i, (b, k) in enumerate([(0, "a"), (31, "a"), (1023, "b")])]
        z, edges = clusters(rows)
        self.assertEqual((z["combined"], z["cross"], len(edges)), (1, 1, 2))


class Contact(unittest.TestCase):
    def setUp(self):
        self.p = dict(iscrowd=0, keypoints=[0]*27+[80, 60, 2, 20, 50, 2]+[0]*18,
                      left_hand_contact="object_contact", right_hand_contact="no_contact",
                      left_obj_id=7, left_hand_state="neither_,_held",
                      left_hand_obj_box=[60, 30, 100, 70])
        self.obj = {7: dict(category_id=5, bbox=[60, 30, 40, 40])}

    def evaluate(self):
        return links(self.p, (100, 100), self.obj, {5: "item"}, Counter(),
                     dict(zone=Counter(), object=Counter()))

    def test_state_and_position(self):
        item, = self.evaluate()
        self.assertEqual(item, ("item", 1, 1, "neither_,_held", True))
        self.p["right_hand_contact"] = "inconclusive"
        self.assertFalse(self.evaluate())

    def test_unlabeled(self):
        del self.p["right_hand_contact"]
        self.assertFalse(self.evaluate())

    def test_no_placeholder_or_repeat(self):
        self.p.update(right_obj_id=7, right_hand_contact="object_contact")
        self.assertFalse(self.evaluate())
        self.p["right_hand_contact"] = "no_contact"
        self.obj[7]["category_id"] = 1000
        self.assertFalse(self.evaluate())

    def test_box_types_and_permutation(self):
        self.assertEqual(center([10, 20, 4, 8]), xyxy([10, 20, 14, 28]))
        self.assertIsNone(xyxy("None"))
        w = [(6, 3), (2, 4)]
        self.assertEqual(align(w, w), "linked")
        self.assertEqual(align(w, w[::-1]), "swapped")
        self.assertEqual(align(w, [w[0]]*2), "tie")
        self.assertEqual(align(w, [None, w[0]]), "missing")
