"""Synthetic projection, accounting and matched inference checks for MQ136.

Run python -B -m unittest discover -s tests -p 'test_mq136*.py' -v.
No model, image archive or answers are required.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq136_select import project, scopes, parse, request
from mq136_lock import policies, replay
from mq136_score import metrics, sensitivity, main, lock
from mq136_audit import body_pair

same = np.testing.assert_array_equal


def legs(x=20, other=80, ys=(10, 40, 50, 60)):
    a = [[0, 0, 0] for _ in range(133)]
    for i, v in enumerate(ys):
        a[13+i] = [other if i%2 else x, v, .5]
    return a


def cases():
    # Pair, reversed request, insufficient separation, no polarity, rejected, no action.
    return dict(direction=np.array([1, 1, 1, 1, 1, 0], bool), pol=np.array([1, -1, 1, 0, 1, 0]),
                box=np.array([1, 2, 1, 1, -1, 0]), mapping=np.array([1, -1, 0, -1, 0, 0]),
                low=np.array([1, 1, 0, 1, 0, 0]), height=np.array([1, -1, -1, 1, 0, 0]))


class Projection(unittest.TestCase):
    def test_mirroring_preserves_anatomical_vote(self):
        for x, other, h in [(20, 80, 1), (80, 20, -1)]:
            a = legs(x, other)
            code, vote, centers, state = project(a, (100, 100), "leg")
            p, v, s = body_pair(a, (100, 100), "leg")
            self.assertEqual((code, vote, state), (h, 1, "pair"))
            self.assertEqual((centers, vote, state), (sorted(p), v, s))

    def test_ankles_alone_can_point_the_other_way(self):
        self.assertEqual(project(legs(ys=(5, 80, 70, 40)), (100, 100), "leg")[1], 1)

    def test_missing_or_out_of_frame_knee(self):
        for p in ([80, 40, .499], [100, 50, 1]):
            a = legs()
            a[13] = p
            self.assertEqual(project(a, (100, 100), "leg"), (0, 0, [], "missing"))

    def test_tie_preserves_pair_without_direction(self):
        a = legs(ys=(10, 20, 50, 40))
        self.assertEqual(project(a, (100, 100), "leg")[-1], "tie")

    def test_separation_is_in_frame_units(self):
        a = legs(20, 28, ys=(10, 10, 50, 50))
        self.assertEqual(project(a, (100, 100), "leg")[-1], "tie")
        self.assertEqual(project(a, (400, 400), "leg")[-1], "spacing")
        self.assertEqual(project(legs(20, 20), (100, 100), "leg")[-1], "spacing")

    def test_mean_of_available_toes(self):
        a = legs()
        for i, y in enumerate((10, 30, 30, 90, 50, 20)):
            a[17+i] = [70 if i >= 3 else 20, y, 0 if i == 3 else .5]
        self.assertEqual(project(a, (100, 100), "foot"),
                         (1, 1, [(20., 25.), (70., 35.)], "pair"))
        self.assertEqual(body_pair(a, (100, 100), "foot")[1], 1)

    def test_image_only(self):
        with patch("mq136_select.image") as load:
            r = request(dict(name="x", sha="y", question="hidden", pol=1), [20, 20])
            self.assertEqual(r, dict(name="x", sha="y", size=[20, 20]))
            load.return_value.close.assert_called_once()

    def test_future_and_subject_are_not_polarities(self):
        for q in ("Which foot is about to step forward?", "Which leg of the middle girl steps back?"):
            self.assertEqual(parse(q)[:2], (0, 0))
        self.assertEqual(parse("Which foot is stepping back?")[:2], (2, -1))


class Dispatch(unittest.TestCase):
    def test_disjoint_support(self):
        m = scopes(cases())
        same(np.flatnonzero(m["main"]), [0, 1])
        same(np.flatnonzero(m["extra"]), [2])
        same(np.flatnonzero(m["unresolved"]), [3])
        same(np.flatnonzero(m["rest"]), [3, 4])

    def test_polarity_not_applied_to_low_control(self):
        v = {k: a[m] for k, m, a in policies(cases()) if a is not None}
        same(v["P"], [1, -1])
        same(v["L"], [1, 1])
        same(v["U"], -v["L"])
        same(v["ER"], [-1, 1, 1])
        same(v["E"], [1, -1, -1])

    def test_tied_middle_not_covered_by_height(self):
        z = cases()
        z["low"][0] = 0
        self.assertFalse(scopes(z)["extended"][0])

    def test_cost_even_if_box_rejected(self):
        d = dict(categories=np.array([1, 2, 2, 1, 2, 1]))
        v = dict(M=np.tile([-1, 1], (6, 1)), Q=np.tile([1, -1], (6, 1)))
        b = dict(M=np.tile([1, 20, 30, 1, 0, 0, 0, 0], (6, 1)),
                 Q=np.tile([2, 50, 60, 1, 0, 1, 1, 1], (6, 1)))
        b["Q"][1:3, 6] = 2
        answers, charges = replay(d, cases(), v, b)
        same(charges["E"][4], [1, 20, 30, 1, 0, 1, 2, 0])
        same(charges["P"][2], [1, 20, 30, 1, 0, 1, 2, 1])
        same(charges["E"][2], [0, 0, 0, 1, 0, 1, 2, 1])
        same(charges["E"][3], b["M"][3])
        same(charges["EQ"][:3], b["Q"][:3])
        same(answers["P"][2:], v["M"][2:])
        same(answers["EQ"][2], [1, -1])
        same(answers["E"][2], [-1, -1])

    def test_support_needs_a_paid_box(self):
        z = cases()
        z["box"][0] = -1
        with self.assertRaises(ValueError):
            list(policies(z))


class Accounting(unittest.TestCase):
    def test_scoring_checks_seal_before_answers(self):
        with patch("mq136_score.seal", side_effect=ValueError), patch("mq136_score.answers") as read:
            with self.assertRaises(ValueError):
                main(None, None, None, Path("."), "bad", None)
            read.assert_not_called()

    def test_cluster_influence_and_joint_errors(self):
        h = {k: np.ones((3, 2), bool) for k in lock.ARMS}
        h["M"][:2] = False
        h["E"][-1] = False
        g = np.array([0, 0, 1])
        c = metrics(h, g, g)["comparisons"]["E-M"]
        same(c["net"], [1, 1])
        same(c["prompt_pp"], [0, 0])
        same(c["drop_group_range"], [[-1, -1], [2, 2]])
        self.assertEqual((c["recovered"], c["introduced"]), (2, 1))
        self.assertIsNone(sensitivity(np.ones((3, 2)), np.zeros(3)))


if __name__ == "__main__":
    unittest.main()
