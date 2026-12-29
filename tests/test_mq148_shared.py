"""Validate the MQ148 public transition reconstruction on toy and archive counts.

python -B -m unittest discover -s tests -p 'test_mq148*.py' -v
"""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper.human_spatial_v4 import decompose as panel


class SharedTransitions(unittest.TestCase):
    def test_histogram_recovers_all_small_cases(self):
        for counts in product(range(4), repeat=4):
            correct = [sum(counts[i:]) for i in range(1, 4)]
            rec = dict(correct=correct, none=counts[0], all=counts[3])
            self.assertEqual(panel.histogram(sum(counts), rec), list(counts))

    def test_impossible_counts(self):
        with self.assertRaises(ValueError):
            panel.histogram(4, dict(correct=[4, 4, 3], all=1, none=0))
        with self.assertRaises(ValueError):
            list(panel.flows([1, 2, 0, 0], [1, 0, 0, 2], 3, 2, 1, 0))

    def test_marginal_totals_can_be_ambiguous(self):
        # Same pre/post histograms and number of new misses, two possible losses.
        result = list(panel.flows([0, 1, 0, 1], [1, 0, 0, 1], 2, 1, 0, 1))
        self.assertEqual(len(result), 2)
        self.assertEqual({tuple(panel.change_counts(m)) for m in result},
                         {(1, 1, 0, 0), (0, 0, 1, 1)})

    def test_exhaustive_binary_cell_flows(self):
        for raw in product(range(2), repeat=8):
            x = [list(raw[i:i+2]) for i in range(0, 8, 2)]
            h = [sum(row) for row in x]
            win = sum(row[1] for row in x)
            loss = sum(h) - win
            result = panel.flows(h, [loss, 0, 0, win], sum(h), win, x[0][1], loss-x[0][0])
            self.assertIn(x, result)

    def test_published_tables(self):
        result = panel.derive()
        self.assertEqual(result["changes"], [19, 5, 7, 7])
        self.assertEqual(sum(row[1] for row in result["transitions"]), 33)
        self.assertEqual(result["transitions"][0][1], 6)
        self.assertEqual(result["transitions"][3][0], 1)


if __name__ == "__main__":
    unittest.main()
