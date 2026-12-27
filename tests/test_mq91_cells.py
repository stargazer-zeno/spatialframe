"""MQ91 raster geometry checks. CPU-only unittest discovery, no data files."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq91_cells import indices, inspect, grid


class Cells(unittest.TestCase):
    def test_edge(self):
        self.assertEqual(indices([0, 1.5, 2, 31, 31.9], 32, 16).tolist(), [0, 1, 1, 15, 15])

    def test_collision(self):
        p = grid([160, 160], [[1, 1], [6, 6]], (1, 1), ([], []))
        self.assertFalse(p["distinct"])
        self.assertFalse(p["clean_pair"])

    def test_occupied(self):
        p = grid([160, 160], [[5, 5], [15, 5]], (1, 1), ([0], [0]))
        self.assertTrue(p["distinct"])
        self.assertEqual(p["clean_points"], 1)
        self.assertFalse(p["clean_pair"])

    def test_markers(self):
        p = inspect([480, 480], [[124, 150], [250, 232]])
        self.assertEqual(p["clean_pair"], p["both_clean"])
        self.assertEqual(p["inside_pair"], p["both_inside"])
        self.assertTrue(p["distinct"])
