"""Synthetic MQ124 pose, control, lock, replay cost and label-gating tests."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq72_observe import measurements as previous, FIELDS
from mq124_policy import decide, observe
from mq124_replay import schedule, execute
from mq124_audit import scalar
import mq124_score


class MeasureTests(unittest.TestCase):
    def setUp(self):
        self.pts = np.zeros((133, 3))
        self.size = (200, 200)
        self.direct = dict(i=1, kind="direct", order=1, vote=0, h=0, xy=[],
                           use=dict(depth=0, detector=2, crop=1))

    def case(self, question):
        part = question.lower().split()[1]
        code, obs, complete, reason, votes = observe(question, self.pts, self.size)
        self.assertEqual(votes, scalar(self.pts, self.size, part, code))
        return obs, complete, reason, votes

    def test_one_knee_does_not_block_ankle_comparison(self):
        self.pts[13] = (80, 110, 1)
        self.pts[15], self.pts[16] = (70, 170, .5), (70, 140, 1)
        self.assertEqual(previous(self.pts, self.size, "leg")[0], 0)
        obs, count, reason, votes = self.case("Which leg is in the air?")
        self.assertEqual((count, reason, votes), (1, "accepted", (1, 1, 0)))
        self.assertTrue(np.isnan(obs[:, FIELDS.index("bend")]).all())
        self.assertEqual(self.case("Which leg is bent?")[2], "missing")

    def test_same_x_but_both_chains_available(self):
        self.pts[[11, 13, 15]] = [(80, 40, 1), (80, 80, 1), (100, 80, 1)]
        self.pts[[12, 14, 16]] = [(90, 40, 1), (90, 80, 1), (90, 120, 1)]
        self.assertEqual(previous(self.pts, self.size, "leg")[0], 0)
        self.assertEqual(self.case("Which leg is bent?")[3], (-1, -1, -1))
        self.assertEqual(self.case("Which leg is straight?")[3], (1, -1, -1))

    def test_foot_height_needs_toes_and_heel(self):
        self.pts[15], self.pts[16] = (10, 180, 1), (180, 50, 1)
        self.pts[17], self.pts[19], self.pts[22] = (60, 60, 1), (90, 80, 1), (90, 100, 1)
        self.assertEqual(self.case("Which foot is up in the air?")[2], "missing")
        self.pts[21] = (80, 100, .5)
        self.assertEqual(self.case("Which foot is raised?")[3][0], -1)
        self.pts[21, 0] = 200
        self.assertEqual(self.case("Which foot is raised?")[2], "missing")

    def test_zero_length_and_no_reference(self):
        self.pts[[17, 19, 20, 22]] = [(10, 20, 1), (10, 20, 1), (40, 20, 1), (40, 60, 1)]
        self.assertEqual(self.case("Which foot has a raised heel and toes?")[2], "missing")
        self.pts[9], self.pts[10], self.pts[13] = (20, 30, 1), (150, 40, 1), (21, 35, 1)
        self.assertEqual(self.case("Which hand is touching the knee?")[2], "missing")
        self.pts[14] = (90, 120, 1)
        self.assertEqual(self.case("Which hand is touching the knee?")[3][0], -1)

    def test_raised_hand_wrong_predicate_uses_elbows_not_knees(self):
        self.pts[[5, 7, 9]] = [(30, 90, 1), (30, 60, 1), (30, 30, 1)]
        self.pts[[6, 8, 10]] = [(170, 30, 1), (170, 80, 1), (120, 80, 1)]
        self.pts[[11, 13, 15]] = [(80, 40, 1), (80, 80, 1), (100, 80, 1)]
        self.pts[[12, 14, 16]] = [(90, 40, 1), (90, 80, 1), (90, 120, 1)]
        self.assertEqual(self.case("Which hand is lifted?")[3], (-1, -1, 1))

    def test_crossed_order_restores_anatomical_side(self):
        self.pts[9], self.pts[10] = (120, 90, 1), (80, 40, 1)
        h, old = previous(self.pts, self.size, "hand")
        new, _, _, votes = self.case("Which hand is raised?")
        self.assertEqual((h, votes[0]), (-1, 1))
        np.testing.assert_array_equal(new[::-1], old)
        self.pts[:, 0] = 199-self.pts[:, 0]
        self.assertEqual(self.case("Which hand is raised?")[3], votes)

    def test_exact_boundaries_and_abstention(self):
        for code, field, cut in (("up", "height", .035), ("bent", "bend", 10.),
                                 ("raised_heel", "heel", .15)):
            obs = np.zeros((2, len(FIELDS)))
            obs[1, FIELDS.index(field)] = np.nextafter(cut, 0.)
            self.assertEqual(decide(code, obs), ("below_cut", (0, 0, 0)))
            obs[1, FIELDS.index(field)] = cut
            self.assertEqual(decide(code, obs)[1][0], 1)
        self.assertEqual(decide("object", obs), ("no_rule", (0, 0, 0)))

    def test_nonfinite_and_unknown_image(self):
        self.pts[15, 0] = np.nan
        with self.assertRaises(ValueError):
            observe("Which leg is raised?", self.pts, self.size)
        with self.assertRaises(ValueError):
            observe("Which leg is raised?", np.zeros((132, 3)), self.size)

    def test_primary_never_alters_dual_or_missing_support(self):
        for h in (1, -1):
            r = dict(self.direct, kind="original", h=h)
            self.assertEqual(schedule(r, 1), r)
        self.assertEqual(schedule(self.direct, 0), self.direct)
        with self.assertRaises(ValueError):
            schedule(self.direct, 2)

    def test_skip_only_on_active_geometry(self):
        active = schedule(self.direct, -1)
        answer, costs, use = execute([active], [dict(i=1, margins="forbidden")], {})
        self.assertEqual(answer.tolist(), [[-1, -1, -1]])
        self.assertFalse(costs.any())
        self.assertFalse(any(use[k] for k in ("inputs", "crop_poses", "detection_images")))
        with self.assertRaises(ValueError):
            execute([self.direct], [], {})

    def test_no_label_read_for_no_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/"result.json"
            with patch.object(mq124_score, "frozen", return_value=({}, {}, {"M": [0, 0, 0]})), \
                 patch.object(mq124_score, "answers", side_effect=AssertionError("label read")):
                mq124_score.main(None, None, None, "pin", out)
                self.assertTrue(out.is_file())
