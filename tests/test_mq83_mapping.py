"""Decision, pairing, missing controls, exact reassignment and stop criteria."""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq83_check import count
from mq83_mapping import dispatch, geometry, policies
from mq83_null import histogram, reference
from mq83_score import criteria, evaluate


class Mapping(unittest.TestCase):
    def test_schedule(self):
        calls = []
        def act(ix):
            calls.append(ix.tolist())
            return [[3., -1.], [2., 1.]]
        def direct(ix):
            calls.append(ix.tolist())
            return [-1, 1]
        y = dispatch([0, -1, 3, 2, 1, 3], [0, 0, 1, 0, 0, -1], act, direct)
        self.assertEqual(calls, [[2, 5], [0, 3]])
        self.assertEqual(y.tolist(), [-1, -1, 1, 1, 1, -1])

    def test_singles_skip_calls(self):
        self.assertEqual(dispatch([1, -1], [0, 0], None, None).tolist(), [1, -1])

    def test_ties(self):
        y = dispatch([3, 3], [-1, 1], lambda ix: [[1, -1], [1e-12, 0]], None)
        self.assertFalse(y.any())

    def test_binding_invalid(self):
        for state, h in (([3], [0]), ([0], [-1]), ([5], [1]), ([1, 1], [0])):
            with self.assertRaises(ValueError):
                dispatch(state, h, None, None)

    def test_action_invalid(self):
        for val in ([[1]], [[1, np.nan]]):
            with self.assertRaises(ValueError):
                dispatch([3], [1], lambda ix: val, None)

    def test_geometry(self):
        pts = [[0, 0], [8, 8]]
        joint = [[1, 1, 1]]*5 + [[8, 2, 1], [2, 2, 1], [1, 0, .5], [7, 7, .8],
                                   [1, 0, .49], [8, 8, 1]]
        self.assertEqual(geometry(joint, (9, 9), pts), dict(shoulder=-1, elbow=1, wrist=0))
        joint[7:9] = joint[7:9][::-1]
        self.assertEqual(geometry(joint, (9, 9), pts)["elbow"], -1)
        self.assertEqual(geometry(joint, (8, 9), pts)["shoulder"], 0)
        with self.assertRaises(ValueError):
            geometry(joint, (9, 9), pts[::-1])

    def test_equal_distances(self):
        self.assertEqual(geometry([[2, 2, .6]]*11, (5, 5), [[0, 0], [4, 4]]),
                         dict(shoulder=0, wrist=0, elbow=0))

    def test_control_and_fallback(self):
        d = policies(np.array([3, 0]), np.array([1, 0]), np.array([[1, 1], [0, 0]]),
                     np.array([1, -1]), np.zeros(2), *[np.zeros(2, int)]*3)
        self.assertEqual(d["hand"].tolist(), [1, -1])
        self.assertEqual(d["quality"].tolist(), [1, -1])
        self.assertEqual(d["elbow"].tolist(), [-1, -1])


class Reassignment(unittest.TestCase):
    def test_all_tiny_cases(self):
        for n in range(1, 6):
            for need in itertools.product((-1, 0, 1), repeat=n):
                for k in range(n+1):
                    freq = [0]*(n+1)
                    for positive in itertools.combinations(range(n), k):
                        freq[sum(t == (1 if i in positive else -1)
                                 for i, t in enumerate(need))] += 1
                    self.assertEqual(histogram(np.array(need), k).tolist(), freq)
                    self.assertEqual(count(need, k), {i: v for i, v in enumerate(freq) if v})

    def test_two_blocks_and_singleton(self):
        h = np.array([1, -1, -1, 1, 1])
        d = reference(h, h, np.ones(5), np.array([0, 0, 1, 1, 2]), 3)
        self.assertEqual(d["interval"], [4, 8])
        self.assertEqual(d["upper"], .25)
        self.assertEqual(d["expected"], 6)
        self.assertEqual(d["expected_changes"], 2)

    def test_inert_assignment(self):
        h = np.array([-1, 1])
        d = reference(h, np.zeros(2), h, np.zeros(2), 2)
        self.assertEqual(d["variable"], 0)
        self.assertEqual(d["unchanged"], .5)
        self.assertEqual(d["equal"], 1)

    def test_low_support(self):
        n = 6
        hand = np.array([-1, 1]*3)
        state = np.full(n, 3)
        a = np.ones((n, 2))
        y = hand
        ctrl = -np.ones(n, int)
        d = policies(state, hand, a, y, y, ctrl, ctrl, hand)
        info = dict(state=state, hand=hand, shoulder=ctrl, elbow=ctrl, wrist=hand,
                    group=np.arange(n), block=np.arange(n)//2)
        v = evaluate(info, dict(d, action=np.ones(n, int)), y)
        self.assertFalse(criteria({"x": v})["sufficient"])
        self.assertFalse(criteria({"x": v})["blocked"])
        self.assertEqual(v["contrasts"]["common"]["net"], 3)
        self.assertEqual(v["support"]["joint"]["n"], n)


if __name__ == "__main__":
    unittest.main()
