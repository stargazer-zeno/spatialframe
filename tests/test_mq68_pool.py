"""MQ68 synthetic tests. Run unittest discover -s tests -p 'test_mq68*.py'."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq68_predict import choose, donors, PART
from mq68_score import overlap, gate, effects, paired


class Pool(unittest.TestCase):
    def setUp(self):
        self.rows = np.array([[4., 3., -2., 0.], [1., -1., 3., 5.]])
        self.src = np.array([1, 0])

    def test_disagreement(self):
        p = choose(self.rows, self.src)
        np.testing.assert_array_equal(p["Q"], [1, 1])
        np.testing.assert_array_equal(p["U"], [-1, 0])
        np.testing.assert_array_equal(p["I"], [1, 1])
        np.testing.assert_array_equal(p["V"], [1, 1])

    def test_direction(self):
        p = choose(self.rows, self.src)
        for k, v in choose(-self.rows, self.src).items():
            np.testing.assert_array_equal(v, -p[k])

    def test_nonfinite(self):
        self.rows[0, 0] = np.nan
        with self.assertRaises(ValueError):
            choose(self.rows, self.src)

    def test_donors(self):
        group = np.arange(9)
        part = np.repeat(PART, 3)
        np.testing.assert_array_equal(donors(part, group, group), [1, 2, 0, 4, 5, 3, 7, 8, 6])
        for g, p in [(group, group*0), (group*0, group)]:
            with self.assertRaises(ValueError):
                donors(part, g, p)

    def test_no_answer(self):
        z = overlap(choose(self.rows, self.src), np.array([-1, 1]))
        self.assertEqual(z["abstain"], 1)
        self.assertEqual(z["vs_Q"], dict(gained=1, hurt=1, changed=2))

    def test_group(self):
        y = np.ones(4)
        p = {k: -y for k in "AQTVIBD"}
        p["U"] = y
        self.assertEqual(effects(p, y, np.array([1, 1, 1, 2]))["A"]["ci"], [100., 100.])

    def test_prompt_weight(self):
        links = dict(keep=np.array([[0, 1, 0], [0, 2, 0], [1, 2, 1]]), change=np.empty((0, 3), int))
        z = paired({"A": np.array([-1, 1, 1])}, np.ones(3), links)
        self.assertEqual(z["keep"]["A"]["macro"], .5)
        self.assertIsNone(z["change"]["A"]["macro"])

    def test_gate(self):
        z = dict.fromkeys("AQVTZIBD", 10)
        c = {name: dict(z, U=11) for name in ("hand", "lower", "active")}
        g = dict.fromkeys("AQ", dict(ci=[.1, 1.]))
        p = dict(change=dict(n=2, U=dict(macro=.5), A=dict(macro=.5)))
        self.assertTrue(all(gate(c, g, p).values()))
        c["lower"]["U"] = 9
        self.assertFalse(gate(c, g, p)["parts"])
        g["Q"]["ci"][0] = 0
        self.assertFalse(gate(c, g, p)["interval"])
