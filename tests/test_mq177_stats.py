"""MQ177 synthetic tests for group weighting, decoding and contrast signs.

python -B -m unittest discover -s tests -p 'test_mq177_stats.py' -v
Uses no real responses. Exercise the second calculation against small known tables.
"""
from pathlib import Path
import unittest
import sys
from itertools import product
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq176_audit import independent, region
from mq177_readout import decode, changes
from mq177_stats import grouped, interaction, summary
from mq177_audit import check_dist


class Contrasts(unittest.TestCase):
    def test_corners(self):
        d = np.array([[1,-1,-1,1],[-1,1,1,-1]])
        np.testing.assert_array_equal(interaction(d),[4,-4])

    def test_additive(self):
        d = np.array([[-1,0,0,1],[0,0,1,1],[1,0,1,0]])
        np.testing.assert_array_equal(interaction(d),np.zeros(3))

    def test_bounds(self):
        with self.assertRaises(ValueError):
            interaction(np.array([[1,2,-1,1]]))

    def test_scaling(self):
        z = grouped(np.array([4,0,1,-1]),np.array([0,0,0,1]))
        self.assertEqual(z["pp"],100.)
        self.assertEqual(z["p"],1.0)
        np.testing.assert_allclose(z["leave_pp"],[-100.,500./3])

    def test_cancel_within_groups(self):
        g = np.array([1,1,2,2,3,3])
        z = grouped(np.array([1,-1,-2,2,3,-3]),g)
        self.assertEqual((z["active"],z["p"],z["interval_pp"]),(0,1.,[0.,0.]))

    def test_exact_two_sided(self):
        w = np.array([2,3,1,-1,2])
        draws = list(product([-1,1],repeat=len(w)))
        expected = (abs(np.array(draws)@w) >= abs(w.sum())).mean()
        self.assertEqual(grouped(w,np.arange(len(w)))["p"],expected)

    def test_second_algorithm(self):
        d = np.array([1,4,-3,2,1,-2,0,0,1,0])
        g = np.array([5,3,2,6,2,0,2,6,6,3])
        check_dist(d,g,grouped(d,g),region(g))

    def test_only_wrong_cell_changes(self):
        hits = np.zeros((6,4,4),bool)
        hits[:2,1,1] = True
        hits[2:5,2,0] = True
        z = summary(hits,np.array([1,1,2,3,4,5]),True)["R"]
        self.assertEqual(z["net"],[0,2,-3,0])
        self.assertEqual(z["vs_L"],1)
        self.assertEqual(z["original"]["total"],0)

    def test_flip_or_tie(self):
        a = np.ones((4,4,4),int)
        a[:2,1,0] = -1
        a[2,1,0] = 0
        self.assertEqual(changes(a)["question_O"]["L"],dict(opposite=2,same=1,unresolved=1))

    def test_bad_linkage(self):
        with self.assertRaises(ValueError):
            grouped(np.array([2,3]),np.array([1,1]))


class Grid(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(42)
        return {a:dict(grid=[[1,2,2],[1,2,2]], tokens=[33,33], free_mib=40000, seconds=0.25,
                       scores=rng.normal(size=(2,14)).tolist()) for a in "LRB"}

    def test_replay(self):
        block = self.fixture()
        raw, fees, sec = decode(block,block["L"]["grid"])
        self.assertEqual(fees,[66]*3)
        self.assertEqual(sec,[.25]*3)
        for h in (-1,1):
            v = independent(dict(values=block),h)[0]
            np.testing.assert_array_equal(v[:4],np.sign(raw)*h)

    def test_bad_prompt(self):
        block = self.fixture()
        block["B"]["tokens"][0] += 1
        with self.assertRaises(ValueError):
            decode(block,block["L"]["grid"])

    def test_bad_pixels(self):
        block = self.fixture()
        block["R"]["grid"][0][1] += 1
        with self.assertRaises(ValueError):
            decode(block,block["L"]["grid"])
