"""Synthetic geometry, alignment, resampling and endpoint tests for MQ26.

Usage: python -B -m unittest discover -s tests -p 'test_mq26*.py' -v.
No private archives or MirrorQA answers are used.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq26_fit import geometry, proper, oof, provenance, VIEWS, TARGETS
from mq26_metrics import ranking, weighted, xor_contrast, decisions, gate, CELLS
from mq26_score import sealed, qa
from mq26_single import answers


def joints():
    p = np.zeros((133, 3))
    p[5:11] = [[20, 10, .5], [70, 10, .5], [30, 30, .8], [60, 30, .9],
               [20, 50, .9], [70, 50, .9]]
    return p


class Geometry(unittest.TestCase):
    def test_fallbacks(self):
        y, ok, fb, cross = geometry(joints(), 100, 100)
        self.assertEqual((y, fb, cross), ([1, 1, 1, -1], 2, 0))
        self.assertTrue(ok.all())

    def test_dense_reversal(self):
        p = joints()
        p[91:96] = [90, 55, .5]
        y, _, fb, cross = geometry(p, 100, 100)
        self.assertEqual((y, fb, cross), ([1, 1, -1, 1], 1, 0))

    def test_invalid_shoulder(self):
        p = joints()
        p[5, 0] = 100
        y, ok, _, cross = geometry(p, 100, 100)
        self.assertEqual((y, cross), ([0, 1, 1, 0], -1))
        self.assertFalse(ok[0])

    def test_narrow(self):
        p = joints()
        p[10] = [21, 80, .5]
        self.assertEqual(geometry(p, 100, 100)[1].tolist(), [True, False, False])

    def test_tie_has_no_order(self):
        p = joints()
        p[10] = [20, 80, .5]
        with self.assertRaises(ValueError):
            geometry(p, 100, 100)

    def test_crossing(self):
        p = joints()
        p[9:11] = p[9:11][::-1]
        y, _, _, cross = geometry(p, 100, 100)
        self.assertEqual((y, cross), ([1, -1, -1, 1], 1))

    def test_endpoint_contact(self):
        self.assertFalse(proper((0, 0), (1, 1), (1, 1), (2, 0)))
        self.assertFalse(proper((0, 0), (2, 2), (1, 1), (3, 3)))


class Probe(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(1).normal(size=(16, 2, 7))
        self.y = np.array([[-1, -1, -1, -1], [-1, -1, 1, 1],
                           [1, 1, -1, 1], [1, 1, 1, -1]]*4)
        self.fold = np.repeat(np.arange(4), 4)

    def test_no_leakage(self):
        a, pa = oof(self.x, self.y, self.fold)
        self.y[:3] *= -1
        b, pb = oof(self.x, self.y, self.fold)
        np.testing.assert_array_equal(a[:4], b[:4])
        np.testing.assert_array_equal(pa[:4], pb[:4])
        self.assertFalse(np.array_equal(a[4:], b[4:]))

    def test_single_view(self):
        a, _ = oof(self.x[:, :1], self.y, self.fold)
        b, _ = oof(np.repeat(self.x[:, :1], 2, 1), self.y, self.fold)
        np.testing.assert_allclose(a, b[:, :1], atol=1e-12, rtol=0)

    def test_invalid_labels(self):
        self.y[0, 2] = 0
        with self.assertRaises(ValueError):
            oof(self.x, self.y, self.fold)

    def test_interaction(self):
        z = self.y[:, 0]+5*self.y[:, 2]+3
        self.assertEqual(xor_contrast(z, self.y), 0)
        self.assertEqual(xor_contrast(self.y[:, 3], self.y), 2)
        self.assertIsNone(xor_contrast(z[:3], self.y[:3]))

    def test_double_error(self):
        x = np.tile(self.y[:, None, :], (1, 4, 1))
        x[..., [0, 2]] *= -1
        avg = decisions(x, self.y)["cell_macro"]
        self.assertEqual(avg["joint"], [0]*4)
        self.assertEqual(avg["composed"], [1]*4)
        self.assertEqual(avg["cancelled"], [1]*4)

    def test_missing_cell_blocks_gate(self):
        cover = dict(strict={k: {"prompts": 5} for k in CELLS})
        model = dict(late=dict(rank=dict(H_given_S=dict(auc=[.6, .7]))),
                     paired=dict(ci=[[.1, .2], [.1, .3]]))
        self.assertTrue(gate(cover, {"q4": model, "q8": model})["passed"])
        cover["strict"]["+-"]["prompts"] = 1
        self.assertFalse(gate(cover, {"q4": model, "q8": model})["passed"])

    def test_matched_pairs(self):
        r = ranking(np.ones((16, 1)), self.y[:, 2], self.fold, self.y[:, 0])
        self.assertEqual((r["pairs"], r["auc"], r["ties"]), (8, [.5], [8]))
        r = ranking(np.ones((16, 1)), self.y[:, 2], self.fold, self.y[:, 2])
        self.assertIsNone(r["auc"])

    def test_product_weights(self):
        r = weighted(np.array([[2, 1, 3], [1, 0, 0]]), [0, 1], [2, 2], np.array([[1.], [0.]]))
        np.testing.assert_allclose(r, [[2/3]])

    def test_modified_prediction(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            files = {name: "bad" for name in ("order.npz", "q4.npz", "q8.npz")}
            for k in files:
                (p/k).write_bytes(b"changed")
            (p/"seal.json").write_text(json.dumps(dict(sources=provenance(), views=VIEWS,
                                                       targets=TARGETS, files=files)))
            with self.assertRaisesRegex(ValueError, "archive differs"):
                sealed(p)

    def test_missing_tool_does_not_score(self):
        r = qa(dict(y=np.array([[0, 1, 1, 0]]), common=np.array([False])),
               dict(direct=np.array([[1, -1]]), product=np.array([[1, 1]])),
               np.array([1]), np.array([1]))
        self.assertEqual(r["all"]["direct"], 0)
        self.assertEqual(r["all"]["shoulder"], dict(available=0, correct=0))

    def test_one_answer_switch(self):
        pred = answers(np.array([[-2, 1], [-1, .9], [0, 0]]),
                       np.array([[1, 1], [-1, -1], [0, 0]]))
        self.assertEqual(pred["A"].tolist(), [-1, -1, 0])
        self.assertEqual(pred["B"].tolist(), [1, 1, 0])
        self.assertEqual(pred["R"].tolist(), [1, -1, 0])
        self.assertEqual(pred["F"].tolist(), [-1, 1, 0])
        self.assertEqual(pred["low"].tolist(), [-1, 1, 0])


if __name__ == "__main__":
    unittest.main()
