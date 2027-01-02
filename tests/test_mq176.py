"""Synthetic colour, anatomical sign, tie and validation tests for MQ176.

python -B -m unittest discover -s tests -p 'test_mq176.py' -v
No GPU, images or answers from the study are used.
"""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq176_views import prompts, scores, convert, ARMS
from mq176_capture import rotate


def fake():
    a = {k:dict(scores=np.zeros((2, 14))) for k in ARMS}
    a["L"]["scores"][0, 8:10] = 2
    a["L"]["scores"][1, 6:8] = 4
    a["R"]["scores"][1, 10:12] = 3
    a["B"]["scores"][0, 10:12] = 5
    return a


class Decision(unittest.TestCase):
    def test_prompts(self):
        for k in ("hand", "foot", "leg"):
            t = prompts("Which "+k+" is higher?", k)
            self.assertIn("Identify the "+k, t["L"])
            self.assertEqual(t["R"].replace("red ring", "blue ring"), t["B"])
            self.assertNotIn("left", t["B"].lower())

    def test_right(self):
        c, s, v = scores(fake())
        np.testing.assert_allclose(c, [2, 4])
        np.testing.assert_allclose(s, [[0, 3], [5, 0]])
        np.testing.assert_allclose(v, [3, 3, 5, 4])

    def test_inverted(self):
        a = fake()
        for v in a.values():
            v["scores"] = v["scores"][::-1]
        np.testing.assert_allclose(scores(a)[2], [-3, -3, -5, -4])

    def test_anatomical(self):
        v = scores(fake())[2]
        np.testing.assert_array_equal(convert(np.stack([v, v]), np.array([1, -1])),
                                      [[1]*4, [-1]*4])

    def test_bias(self):
        a = fake()
        a["R"]["scores"][:, 10:12] += 80
        a["B"]["scores"][:, 12:14] -= 80
        a["L"]["scores"][:, 6:8] += 53
        np.testing.assert_allclose(scores(a)[2], [3, 3, 5, 4])

    def test_tie(self):
        v = np.array([[0, 2e-12, 1e-12, -1e-12]])
        np.testing.assert_array_equal(convert(v, np.array([-1])), [[0, -1, 0, 0]])

    def test_case_pool(self):
        a = fake()
        a["R"]["scores"][1, 10:12] = [0, np.log(3)]
        self.assertAlmostEqual(scores(a)[2][1], np.log(2))

    def test_orientation_missing(self):
        with self.assertRaises(ValueError):
            convert(np.zeros((1, 4)), np.array([0]))

    def test_nonfinite(self):
        z = fake()
        z["B"]["scores"][0, 13] = np.nan
        with self.assertRaises(ValueError):
            scores(z)

    def test_schedule(self):
        for i in range(223):
            self.assertEqual(set(rotate(i)), set(ARMS))
            self.assertEqual(rotate(i)[0], ARMS[i%3])
