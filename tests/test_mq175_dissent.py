"""Check MQ175 dissent arithmetic by explicit pair enumeration.

python -B -m unittest discover -s tests -p 'test_mq175_dissent.py' -v
Only fabricated votes and synthetic hit patterns are used.
"""
from itertools import combinations, product
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq175_dissent import cells


class Dissent(unittest.TestCase):
    def test_complete(self):
        for side, gold in product([-1, 1], repeat=2):
            for choices in product([-1, 0, 1], repeat=3):
                z, = cells(np.array([choices]), np.array([side]), np.array([gold == side]))
                a = sum([i, j, side].count(gold) >= 2 for i, j in combinations(choices, 2))
                b = int(side == gold) + 2*int(choices.count(gold) >= 2)
                self.assertEqual((z["stagger"], z["sync"]), (a, b))

    def test_invalid_tool(self):
        with self.assertRaises(ValueError):
            cells(np.array([[1, 1, 1]]), np.array([0]), np.array([True]))
