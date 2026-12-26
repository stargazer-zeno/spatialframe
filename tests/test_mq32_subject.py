"""MQ32 unit checks. Use unittest discover -s tests -p 'test_mq32*.py'."""
from collections import Counter
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from mq32_subject import propose, rank, route
from mq32_hake import examples, family, first_pair, predict, summarize

A, B = (1, 4, 41, 90), (59, 4, 99, 90)
X, Y = (1, 9, 15, 19), (85, 9, 99, 19)
SIZE = (100, 100)
Q = "Which foot of the athlete is in front?"
H = "Which leg of the athlete holding the football is stepping forward?"


class Subject(unittest.TestCase):
    def test_roles(self):
        self.assertEqual(route(H), ("holding", "sports_ball"))
        self.assertEqual(route("Which foot of the man in the picture is holding the sign?")[0], "plain")
        self.assertEqual(route("Which leg of the other skater is the skater in blue holding?")[0], "other")

    def test_gear(self):
        self.assertEqual(route("Which foot of the skateboarder is in front?"), ("board", "skateboard"))
        self.assertEqual(route("Which leg of the ice skater is bent?")[0], "plain")
        self.assertEqual(route("Which foot of the skier is at the front of the board?")[0], "unclear_gear")

    def test_no_options(self):
        with self.assertRaises(ValueError):
            route(Q+"\nA. Left")

    def test_fallback(self):
        for people in ([], [A, B]):
            self.assertIsNone(propose(Q, people, SIZE, {}, eligible=True))
        self.assertIsNone(propose(Q, [A], SIZE, {}, eligible=False))
        self.assertEqual(propose(Q, [A], SIZE, {}, eligible=True), A)
        for q in ("Which foot of the person in red is in front?", "Which leg of the middle skater is bent?"):
            self.assertIsNone(propose(q, [A], SIZE, {}, eligible=True))

    def test_extreme(self):
        q = "Which foot of the leftmost athlete is stepping forward?"
        self.assertIsNone(propose(q, [A], SIZE, {}, eligible=True))
        self.assertEqual(propose(q, [B, A], SIZE, {}, eligible=True), A)
        self.assertEqual(propose(q.replace("leftmost", "rightmost"), [A, B], SIZE, {}, eligible=True), B)

    def test_object_scope(self):
        for objects in ({}, {"sports_ball": [X, Y]}, {"dog": [Y]}):
            self.assertIsNone(propose(H, [A, B], SIZE, objects, eligible=True))
        for obj, winner in ((X, A), (Y, B)):
            for order in ([A, B], [B, A]):
                self.assertEqual(propose(H, order, SIZE, {"sports_ball": [obj]}, eligible=True), winner)

    def test_ties(self):
        for k in ("central", "largest", "nearest", "overlap"):
            self.assertIsNone(rank([B, A], SIZE, k, (45, 10, 55, 40)))

    def test_overlap(self):
        self.assertEqual(rank([A, B], SIZE, "overlap", X), A)
        self.assertEqual(rank([A, B], SIZE, "overlap", (41, 5, 43, 8)), A)

    def test_invalid(self):
        for box in ((2, 4, 2, 5), (1, 3, 9, 101), (0, 0, float("nan"), 1)):
            with self.assertRaises(ValueError):
                rank([box], SIZE, "largest")

    def test_verbs(self):
        self.assertIsNone(family("person", "hold"))
        self.assertIsNone(family("horse", "ride"))
        self.assertEqual(family("skateboard", "ride"), "board")
        self.assertEqual(family("skateboard", "carry"), "held")

    def test_no_pair(self):
        self.assertIsNone(first_pair([(X, A, {}), (Y, A, {})]))
        self.assertIsNone(first_pair([(X, A, {}), (X, B, {})]))

    def test_pair(self):
        rows = [("dog", "f", SIZE, obj, label, predict([A, B], SIZE, obj))
                for obj, label in ((X, A), (Y, B))]
        d = summarize(rows)
        self.assertEqual(d["pairs"]["nearest_both"], 1)
        self.assertEqual(d["pairs"]["central_changed"], 0)
        self.assertEqual(d["nearest_minus"]["largest"]["photos"], 1)
        self.assertEqual(d["hits"]["largest_ties"], 2)

    def test_join(self):
        name = "HICO_train2015_00000123.jpg"
        people = {(name, SIZE): [dict(box=b, size=SIZE) for b in (A, B)]}
        def make(box, obj):
            return dict(hoi_id=1, human_bbox=box, object_bbox=obj, width=100, height=100)
        labels = [make(A, X), make(A, X), make(B, Y), make(A, Y)]
        data = people, {1: ("dog", "hold")}, {name: dict(dataset="hico-det",
                                                        path_prefix="/train2015", labels=labels)}
        flow = {"held": Counter()}
        one, = examples(data, 0, flow)
        self.assertEqual(one[-1], A)
        self.assertEqual(flow["held"]["shared"], 1)
        self.assertEqual(flow["held"]["unique"], 2)
