"""Exercise MQ155 decision and scoring invariants on synthetic boxes.

python -B -m unittest discover -s tests -p 'test_mq155*.py' -v
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq155_choose import assign, conditioned, decide, propose, reflect
from mq155_eval import effect, mark, partial, score, solution

SIZE = (140, 100)
A, B, C = (0, 0, 40, 90), (100, 0, 140, 90), (50, 10, 90, 70)
P = [C, B, A]
O = [(6, 4, 10, 10), (119, 33, 123, 40)]


class BlindDecisions(unittest.TestCase):
    def test_object_changes_person(self):
        self.assertEqual(propose(P, O, 140)["support"], (1, 2))
        self.assertEqual(propose(P, [(54, 30, 60, 42), O[1]], 140)["support"], (0, 1))

    def test_pairs_ignore_anchor_order(self):
        for cover in (True, False):
            self.assertEqual(conditioned(P, O, cover), conditioned(P, O[::-1], cover))

    def test_full_reflection(self):
        p = propose(P, O, 140)
        self.assertEqual(propose(reflect(P, 140), reflect(O, 140), 140), p)
        self.assertEqual(assign([A, B], O), assign(reflect([A, B], 140), reflect(O, 140)))

    def test_person_permutation_without_ties(self):
        a, b = propose(P, O, 140), propose(P[::-1], O, 140)
        for k in ("area", "support", "nearest", "mirror"):
            self.assertEqual({P[i] for i in a[k]}, {P[::-1][i] for i in b[k]})

    def test_symmetric_optima_follow_rank(self):
        p = [(0, 10, 10, 30), (0, 30, 10, 50), B]
        anchors = [(1, 29, 4, 31), O[1]]
        self.assertEqual(conditioned(p, anchors, True), (0, 2))

    def test_assignments_not_passed_to_ordering(self):
        action = decide(P, O, 140)["support"]
        self.assertEqual(action["indices"], (1, 2))
        self.assertEqual(action["actions"]["horizontal"], (1, 0))

    def test_single_object(self):
        for name in ("nearest", "mirror", "support"):
            self.assertEqual(propose(P, O[:1], 140)[name], (0, 1))
        a = assign(P[:2], O[:1])
        self.assertEqual(a["horizontal"], (None, None))
        self.assertEqual(a["fallback"], (0, 0))

    def test_one_actor_fallback(self):
        a = assign([A], O)
        self.assertEqual(a["cover"], (None, None))
        self.assertEqual(a["fallback"], (0, None))

    def test_missing_everything(self):
        for output in decide([], [], 140).values():
            self.assertEqual(output["indices"], ())
            self.assertTrue(all(x == (None, None) for x in output["actions"].values()))

    def test_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            decide([C, C], O, 140)


class VerificationTest(unittest.TestCase):
    def test_sparse_pair_uncertainty(self):
        from mq155_verify import exact
        self.assertEqual(exact(5, 0), .0625)
        self.assertEqual(exact(1, 0), 1.)
        self.assertEqual(exact(0, 0), 1.)
        self.assertEqual(exact(2, 7), exact(7, 2))

    def test_second_calculation(self):
        from mq155_verify import choose, horizontal
        for weight in (True, False):
            self.assertEqual(choose(P, O, weight), list(conditioned(P, O, weight)))
        who, hits = horizontal([C, A], O, [A, B], O)
        self.assertEqual(who, [1, 0])
        self.assertEqual(hits, [1, 0])

    def test_distinct_chart_denominators(self):
        from mq155_plot import draw
        from mq155_choose import POLICIES
        from xml.etree.ElementTree import fromstring
        data = dict(n=3, totals={k: {"horizontal": {"both": 1, "single": 4}} for k in POLICIES})
        svg = fromstring(draw(data))
        bars = svg.findall(".//{*}rect")
        self.assertEqual(len(bars), 21)
        self.assertAlmostEqual(float(bars[2].attrib["width"]), 266/3, places=2)
        self.assertAlmostEqual(float(bars[4].attrib["width"]), 266*4/6, places=2)


class OutcomeTest(unittest.TestCase):
    def test_single_when_other_actor_absent(self):
        order = partial([A, C], [A, B], SIZE)
        self.assertEqual(order, [0, None])
        hits = mark(order, (0, 1), [0, 1])
        self.assertEqual((hits["single"], hits["old_single"], hits["both"]), (1, 0, 0))
        self.assertEqual((hits["no_option"], hits["without_link"]), (0, 1))

    def test_collision_disables_both(self):
        self.assertEqual(partial([A, C], [A, (1, 1, 40, 91)], SIZE), [None, None])

    def test_duplicate_distinct_from_swap(self):
        repeated = mark([0, 1], (0, 0), [0, 1])
        swap = mark([1, 0], (0, 1), [0, 1])
        self.assertEqual((repeated["repeat"], repeated["swapped"], repeated["single"]), (1, 0, 1))
        self.assertEqual((swap["repeat"], swap["swapped"], swap["single"]), (0, 1, 0))

    def test_overlapping_actors_not_necessarily_usable(self):
        p = [A, (1, 0, 40, 90), B]
        self.assertEqual(partial(p, [A, B], SIZE), [None, 2])
        self.assertEqual(solution(p, [A, B], SIZE, O, [0, 1])["feasible"], 1)

    def test_ceiling_rule_differs_from_arbitrary_order(self):
        s = solution(P, [A, B], SIZE, O, [1, 0])
        self.assertEqual((s["feasible"], s["horizontal"]), (1, 0))

    def test_conditional_change(self):
        result = score({"people": P, "objects": O, "choices": decide(P, O, 140)},
                       [A, B], O, SIZE)["policies"]
        self.assertEqual(result["score"]["horizontal"]["both"], 0)
        self.assertEqual(result["support"]["horizontal"]["both"], 1)

    def test_paired_effect_keeps_people_together(self):
        e = effect([[1, 0], [1, 1]], [[0, 1], [0, 0]])
        self.assertEqual((e["gain"], e["loss"], e["net"]), (3, 1, 2))
        self.assertEqual(e["paired"]["photos"], 2)
        self.assertEqual(e["paired"]["equal_photo"], .5)
