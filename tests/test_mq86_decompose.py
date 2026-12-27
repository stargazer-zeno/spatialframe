"""Verify the four MQ86 margin components using hand-computed examples."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq86_decompose import split, summarize


class Components(unittest.TestCase):
    def test_pure_modes(self):
        grid = np.array([[[1., 1.], [1., 1.]], [[1., 1.], [-1., -1.]],
                         [[1., -1.], [-1., 1.]], [[1., -1.], [1., -1.]]])
        np.testing.assert_array_equal(split(grid), np.eye(4))

    def test_position_beats_content(self):
        z = np.array([[[6., 2.], [-4., -2.]], [[0., 0.], [0., 0.]]])
        result = summarize(z, [[1, -1], [0, 0]], dict(slot=1, tie=1, both=0, wrong=0))
        self.assertEqual(result["zero"], 1)
        self.assertEqual(result["slot_dominates"], 1)
        self.assertAlmostEqual(sum(result["share"].values()), 1)

    def test_shared_errors_are_not_switches(self):
        z = -np.ones((1, 2, 2))
        outcome = summarize(z, [[-1, -1]], dict(slot=0, tie=0, both=0, wrong=1))
        self.assertEqual(outcome["share"]["F"], 1.0)


if __name__ == "__main__":
    unittest.main()
