"""Run unittest discover -s tests -p 'test_mq72*.py' for the MQ72 action grammar."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq72_observe import angle, measurements
from mq72_agent import answer, execute, groups, parse, programs, possible
from mq72_score import outcome, gates
from mq72_verify import matching


class Rules(unittest.TestCase):
    def test_physics(self):
        self.assertEqual(angle((0, 0), (1, 0), (2, 0)), 0.)
        self.assertEqual(angle((0, 0), (1, 0), (1, 1)), 90.)
        self.assertIsNone(angle((0, 0), (0, 0), (1, 1)))
        self.assertIsNone(angle(None, (0, 0), (1, 1)))

    def test_mapping(self):
        pts = np.zeros((133, 3)).tolist()
        pts[9], pts[10] = [90, 10, .9], [10, 90, .8]
        order, obs = measurements(pts, (100, 100), "hand")
        self.assertEqual(order, -1)
        self.assertEqual(execute("up", obs), 1)
        self.assertEqual(execute("up", obs[::-1]), -1)
        self.assertEqual(execute("knee", obs), 0)
        self.assertEqual(execute("up", obs)*order, -1)
        pts[10][2] = .49
        self.assertEqual(measurements(pts, (100, 100), "hand")[0], 0)

    def test_heel_sign(self):
        pts = np.zeros((133, 3))
        pts[17:23] = [[10, 80, 1], [10, 80, 1], [20, 80, 1],
                      [80, 80, 1], [80, 80, 1], [85, 65, 1]]
        h, obs = measurements(pts.tolist(), (100, 100), "foot")
        self.assertEqual(h*execute("raised_heel", obs), 1)

    def test_specificity(self):
        self.assertEqual(parse("Which foot has the heel raised and toes touching ground?"), "raised_heel")
        self.assertEqual(parse("Which leg is bent?"), "bent")
        self.assertEqual(parse("Which leg is straight?"), "straight")
        self.assertEqual(parse("Which foot is in contact with the ice?"), "down")
        self.assertEqual(parse("Which foot is in front of the board?"), "depth")
        self.assertEqual(parse("Which hand is on the hip?"), "waist")
        self.assertEqual(parse("Which hand is holding a phone next to the face?"), "object")

    def test_guard_and_fallback(self):
        obs = np.array([[.001, 10], [.002, 1]])
        self.assertEqual(execute("up", obs, True), 0)
        self.assertEqual(execute("straight", obs), 1)
        self.assertEqual(execute("straight", obs, True), 0)
        self.assertEqual(execute("depth", obs), 0)
        np.testing.assert_array_equal(answer(np.array([1, 0]), np.array([-1, 0]),
                                             np.array([1, 1])), [-1, 1])
        with self.assertRaises(ValueError):
            answer(np.array([-1]), np.array([0]), np.array([1]))

    def test_common_support(self):
        bank = dict(part=np.array(["leg"]*3), tools=np.ones((3, 2, 7)),
                    text=["Which leg is bent?", "Which leg is raised?", "Which leg is in front?"])
        bank["tools"][:, 1, :] += 1
        result = programs(bank)
        for arm in "PMHSW":
            self.assertEqual(result[arm][2], 0)
        self.assertEqual(result["moved"][0], "up")

    def test_group_integrity(self):
        bank = dict(text=["Which foot?", "which    foot?"], group=[1, 1], fold=[0, 1])
        prog = dict(P=np.ones(2), W=np.array([1, -1]))
        bank.update(group=np.array(bank["group"]), fold=np.array(bank["fold"]))
        with self.assertRaises(ValueError):
            groups(bank, prog)
        bank["fold"][:] = 0
        self.assertTrue(possible(groups(bank, prog)[0], prog))

    def test_pseudo_solution(self):
        a, b, c = (np.array(k, bool) for k in ([1, 1], [1, 0], [0, 0]))
        self.assertEqual(outcome([0, 1], a, b), "support")
        self.assertEqual(outcome([0, 1], b, a), "reverse")
        for other in (a, c):
            self.assertEqual(outcome([0, 1], a, other), "neither")

    def test_unique_components(self):
        group = [0, 0, 1, 2, 3]
        pairs = matching([(0, 2), (1, 3), (2, 4)], group, 12)
        self.assertEqual(len({group[i] for edge in pairs for i in edge}), 2*len(pairs))

    def test_separate_gates(self):
        d = dict(support=7, reverse=0, types=["up", "down"], folds=[0, 1, 2])
        stats = dict(gaps={k: dict(pp=2., ci=[.1, 3]) for k in "RHW"},
                     arms={k: dict(hand=2, foot=2, leg=2) for k in "PR"})
        self.assertTrue(gates({"a": stats}, d)["advance"])
        self.assertFalse(gates({"a": stats}, d)["train"])
        d["support"] = 8
        self.assertTrue(gates({"a": stats}, d)["train"])
