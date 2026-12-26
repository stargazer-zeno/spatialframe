"""Synthetic MQ49 tests. Run unittest discover -s tests -p 'test_mq49*.py'."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq35_swap import grid, edges
from mq49_cross import project, cross
from mq49_score import pair_summary, passes, CONTROLS, REPORT, run


class Projection(unittest.TestCase):
    def test_input_and_head(self):
        s = np.zeros((2, 2))
        h = np.ones(2)
        w = np.zeros((2, 4, 3))
        w[0, :, 1] = 1.
        w[1, :, 2] = [1., -1., 1., -1.]
        m = grid(s, np.array([[3., -1.], [0., 0.]]), h, w)
        r = edges(m, h, "color")
        self.assertEqual(r["changed_edges"], dict(input_only=2, head_only=2, mixed=0, neither=0))
        np.testing.assert_equal(project(m), [[1]*4, [1, -1, 1, -1]])

    def test_project_preserves_head_and_option(self):
        rng = np.random.default_rng(19)
        m = rng.normal(size=(5, 4, 4))
        expected = [[np.sign(row[j, j]+row[j, j ^ 1]) for j in range(4)] for row in m]
        np.testing.assert_equal(project(m), expected)
        m[:, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            project(m)

    def test_reversal_and_fallback(self):
        w = np.zeros((3, 4, 3))
        w[:, :, 1] = 1
        f = dict(s=np.ones((3, 2)), h=np.array([-1, 1, 0]), w=w,
                 u=np.array([[3., -3.], [3., -3.], [0., 0.]]))
        base = dict(H=np.ones((3, 4)), BBh=np.ones((3, 4)), SA=np.ones((3, 4)),
                    M=np.array([[-1, 1]*2, [1, -1]*2, [1]*4]))
        r = cross(f, np.ones((3, 2)), w, base)
        np.testing.assert_equal(r["P"], [[0]*4, [0]*4, [1]*4])
        base["M"][0, 0] = 1
        with self.assertRaisesRegex(ValueError, "diagonal drift"):
            cross(f, np.ones((3, 2)), w, base)

    def test_prompt_equal_weight_and_missing(self):
        y = np.array([1, -1, 1, -1, 1])
        e = np.array([[0, 1, 7], [2, 1, 7], [3, 4, 9]])
        p = {key: np.repeat(y[:, None], 4, axis=1) for key in REPORT}
        p["P"][4] = -1
        p["M"][0, 1] = -1
        p["M"][4, 1] = -1
        p["M"][3, 1] = 1
        p.update(h=np.array([1, 1, -1, 0, 1]), u=np.ones((5, 2)))
        result = pair_summary(e, p, y, np.array([1, 1, 1, 2, 2]))
        self.assertAlmostEqual(result["both"]["P"], .5)
        self.assertEqual((result["M_one_flip"], result["M_two_flip"], result["M_joint_flip"]), (1, 1, 2))
        self.assertEqual([v["n"] for v in result["order"].values()], [1, 1, 1])
        self.assertNotIn("action_rate", result["order"]["missing"])
        self.assertEqual(pair_summary(e[:0], p, y, None), {"n": 0})

    def test_pass_requires_change_keep_and_all_controls(self):
        item = {k: dict(mean=dict(ci=[1, 2]), all=dict(ci=[1, 2])) for k in CONTROLS}
        pair = {t: dict(clusters=2, P_minus={k: dict(ci=[1, 2], pp=1) for k in CONTROLS})
                for t in ("change", "keep")}
        self.assertTrue(passes(item, pair))
        pair["keep"]["P_minus"]["BBh"]["pp"] = -1
        self.assertFalse(passes(item, pair))
        pair["keep"]["P_minus"]["BBh"]["pp"] = 0
        item["M"]["all"]["ci"][0] = 0
        self.assertFalse(passes(item, pair))
        self.assertFalse(passes({}, {"change": {"n": 0}}))

    def test_missing_seal_prevents_answer_access(self):
        with patch("mq49_score.load", return_value=dict(code={})), \
             patch("mq49_score.labels") as labels, self.assertRaises(ValueError):
            run(None, None, None, Path("."), None)
        labels.assert_not_called()
