"""MQ154 offline tests for actor exclusivity, order, missing rows and metadata.

Run with python -B -m unittest discover -s tests -p 'test_mq154*.py' -v.
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq154_schema as schema
from mq154_assign import select
from mq154_pairs import eligibility
from mq154_gaps import support
from mq154_score import align, evaluate, freeze, identify

SIZE = (90, 50)
P = [(0, 0, 50, 50), (30, 0, 90, 50)]
B = [(5, 10, 15, 20), (60, 10, 70, 20)]


class AssignmentTest(unittest.TestCase):
    def test_actor_or_candidate_swap(self):
        self.assertEqual(select(P, B)["joint"], (0, 1))
        for method, choice in select(P, B).items():
            self.assertEqual(select(P[::-1], B)[method], choice[::-1])
            if method != "first":
                self.assertEqual(select(P, B[::-1])[method], (1, 0))

    def test_joint_resolves_collision(self):
        boxes = [(35, 10, 45, 20), (0, 10, 4, 20)]
        answers = select(P, boxes)
        self.assertEqual(answers["cover"], (0, 0))
        self.assertEqual(answers["joint"], (1, 0))

    def test_one_or_no_object(self):
        d = evaluate(freeze(P, B[:1]), B, [0, 1])
        self.assertEqual(d["outcome"]["cover"]["singles"], 1)
        self.assertFalse(d["outcome"]["joint"]["complete"])
        self.assertFalse(d["info"]["can_pair"])
        self.assertTrue(all(pair == (None, None) for pair in select(P, []).values()))

    def test_ambiguous_and_missing_actors(self):
        self.assertIsNone(align(P[:1], P, SIZE))
        self.assertIsNone(align([P[0], P[0]], P, SIZE))
        self.assertEqual(align(P[::-1], P, SIZE), [1, 0])
        d = evaluate(freeze(P, B), B, None)
        self.assertEqual(d["outcome"]["joint"]["singles"], 0)

    def test_optimistic_support_requires_two_indices(self):
        self.assertFalse(support(P[:1], P[:1]*2, False))
        self.assertTrue(support(P, P, False))
        self.assertFalse(support(B[:1]*2, B, True))

    def test_ties_do_not_leak_order(self):
        choices = select(P, [B[0], B[0]])
        for k in ("joint", "horizontal", "cover", "nearest"):
            self.assertEqual(choices[k], (None, None))
        self.assertIsNone(identify(B[0], [B[0]]*2))

    def test_true_swap_vs_collision(self):
        swap = evaluate(freeze(P, B), B[::-1], [0, 1])["outcome"]
        self.assertTrue(swap["joint"]["swapped"])
        self.assertFalse(swap["first"]["swapped"])
        self.assertTrue(swap["first"]["same"])

    def test_threshold_and_strictness(self):
        self.assertEqual(identify((5, 10, 10, 20), B), 0)
        self.assertIsNone(identify((5, 10, 9, 20), B))


class PairTest(unittest.TestCase):
    def reason(self, extra):
        people = [dict(box=p, size=SIZE) for p in P]
        return eligibility(list(zip(P, B))+extra, SIZE, people)

    def test_uncertain_ownership(self):
        self.assertEqual(self.reason([((16, 0, 70, 50), B[0])]), "owner_unclear")

    def test_multiple_or_shared(self):
        self.assertEqual(self.reason([(P[0], B[1])]), "multiple")
        people = [dict(box=p, size=SIZE) for p in P]
        self.assertEqual(eligibility([(p, B[0]) for p in P], SIZE, people), "shared_or_overlap")

    def test_all_views_must_agree(self):
        self.assertEqual(self.reason([(P[0], (6, 10, 16, 20))]), "eligible")
        self.assertEqual(self.reason([(P[1], (5, 4, 4, 3))]), "invalid")


class MetadataTest(unittest.TestCase):
    def test_absent_section_stays_unknown(self):
        info = schema.head_fields('{"categories":[{"name":"object"}],"images":[{"id":1},')
        self.assertEqual(info, dict(categories=["object"], images=["id"], annotations=None))

    def test_refuse_unbounded_or_wrong_archive(self):
        for code, issue in ((200, "status"), (206, "version")):
            with self.assertRaisesRegex(ValueError, issue):
                schema.decode(f"HTTP/1.1 {code} OK\r\n\r\n".encode()+b"x"*schema.LENGTH)
