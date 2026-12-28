"""Non-oracle support tests for mq107_support. Use unittest discover."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq107_support import support


class Support(unittest.TestCase):
    def setUp(self):
        self.s, self.r = [4, 2, 44, 20], [30, 80, 100, 100]

    def test_clip(self):
        out = support(self.s, self.r, [], [])
        self.assertEqual(out["Z"], [0, 0, 64, 29])
        self.assertEqual(out["H"], out["P"])
        self.assertEqual(out["H"], out["A"])

    def test_two_centers_rejected(self):
        both = [0, 0, 140, 110]
        for k in "PA":
            self.assertEqual(support(self.s, self.r, [both], [both])[k], self.s)

    def test_rank_and_size(self):
        first = [5, 10, 50, 36]
        second = [0, 0, 120, 50]
        out = support(self.s, self.r, [first, second], [first, second])
        self.assertEqual(out["P"], second)
        self.assertEqual(out["A"], [4, 2, 50, 36])
        self.assertEqual(support(self.r, self.s, [second], [first])["A"], self.r)
