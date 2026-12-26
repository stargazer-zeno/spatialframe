"""MQ44 synthetic controls for actor/side selection and paired scoring.

Run unittest discovery with test_mq44*.py. Uses no training files.
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq44_actors import choose, cost, describe, evaluate, predict


def person(i, box, hands):
    return dict(box=box, size=(100, 100), hands=hands, points=[None, None], person=i)


class Actors(unittest.TestCase):
    def setUp(self):
        self.obj = (45, 45, 55, 55)
        self.a = person(10, (0, 0, 60, 100), [(20, 50), None])
        self.b = person(20, (40, 0, 100, 90), [(49, 50), (70, 60)])

    def test_edges_and_center(self):
        self.assertLess(cost((50, 50), self.obj), cost((54, 50), self.obj))
        self.assertLess(cost((55, 55), self.obj), cost((56, 50), self.obj))

    def test_no_hand(self):
        self.assertEqual(choose([(0, self.a)], self.obj, "points"), (None, None))

    def test_tie_in_person(self):
        self.a["hands"] = [(49, 50), (51, 50)]
        self.assertEqual(choose([(0, self.a)], self.obj), (0, None))

    def test_tie_across_people(self):
        self.a["hands"][0] = (51, 50)
        self.assertEqual(choose(enumerate([self.a, self.b]), self.obj), (None, None))

    def test_shuffle(self):
        for i, group in enumerate(([self.a, self.b], [self.b, self.a])):
            got = predict(group, (100, 100), self.obj)
            self.assertEqual(got["overlap"], (i, 0))
            self.assertEqual(got["joint"], (1-i, 0))

    def test_same_side_wrong_actor(self):
        r = dict(photo="p", size=self.a["size"], name="cup", people=2, person=20,
                 side=0, obj=self.obj, box=self.b["box"])
        objects = {("p", r["size"], "cup"): {self.obj, (5, 5, 10, 10)}}
        row = evaluate(r, {"p": [self.a, self.b]}, objects)
        self.assertFalse(row["clustered"])
        report = describe([row, row])
        self.assertEqual(report["methods"]["overlap"]["wrong_actor_side_hit"], 2)
        self.assertEqual(report["gains"], 2)
        self.assertEqual(report["photos"], 1)
        self.assertEqual(report["methods"]["wrist"]["answer"], 0)
