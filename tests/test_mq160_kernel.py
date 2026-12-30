"""Synthetic controls for MQ160. No GPU, weights, or training examples."""
from pathlib import Path
import sys
import unittest
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq158_replay import gram_cache, matrices
from mq160_kernel import cross, READS, scores
from mq160_plan import transform, donor_index, flags, ORDER
from mq160_extract import similarity


class Turn(unittest.TestCase):
    def test_non_square_order(self):
        x = np.arange(15).reshape(3, 5).astype("uint8")
        im = Image.fromarray(x)
        j = np.rot90(x)
        expected = [j, j[:, ::-1], np.rot90(j, 2), j[::-1]]
        for mode, target in zip(ORDER, expected):
            np.testing.assert_array_equal(transform(im, True, mode), target)
        with self.assertRaises(ValueError):
            transform(im, True, "j")

    def test_xy_is_not_an_oriented_area(self):
        # Two columns are directed edges. Rotate the entire coordinate system.
        edges = np.array([[2, 3], [4, 9]])
        j = np.array([[0, -1], [1, 0]])
        h = np.diag([-1, 1])
        def read(a):
            return np.array([a[:, 0].prod(), round(np.linalg.det(a))])
        raw = read(edges)
        np.testing.assert_array_equal(read(h@edges), -raw)
        np.testing.assert_array_equal(read(j@j@edges), raw)
        np.testing.assert_array_equal(read(j@edges), raw*[-1, 1])

    def test_train_only_rectangular_kernel(self):
        x = np.random.default_rng(55).normal(size=(4, 33, 8))
        tr = np.arange(33) < 24
        query = x[:, ~tr]
        actual = cross(x[:, tr], query)
        reference = matrices(gram_cache(x), tr)
        order = [8, 0, 4]
        subset = cross(x[:, tr], query[:, order])
        for k in READS:
            np.testing.assert_allclose(actual[k], reference[k][~tr][:, tr], atol=1e-12)
            np.testing.assert_allclose(actual[k][order], subset[k], atol=1e-12)

    def test_reflection_and_roll_response(self):
        rng = np.random.default_rng(100)
        t, q = rng.normal(size=(4, 16, 8)), rng.normal(size=(4, 3, 8))
        w = {k: np.r_[rng.normal(size=16), 0.] for k in READS}
        s = scores(t, q, w)
        for ix, scale in [([1, 0, 3, 2], -1), ([2, 3, 0, 1], 1)]:
            r = scores(t, q[ix], w)
            for k in ("body", "P"):
                np.testing.assert_allclose(r[k], scale*s[k], atol=1e-12)
        with self.assertRaises(ValueError):
            scores(t, q, dict(w, native=np.ones(10)))

    def test_calibration_threshold_input(self):
        t = np.arange(1, 25, dtype=float).reshape(4, 2, 3)
        s = similarity(t, t)
        self.assertAlmostEqual(s["min_cos"], 1.)
        self.assertEqual(s["exact_vectors"], 8)
        self.assertLess(similarity(t, -t)["min_cos"], -.99)
        with self.assertRaises(ValueError):
            similarity(t, t*0)

    def test_donor_not_across_fold_or_prompt(self):
        rows = [dict(question=k, options=["a", "b"], sha=i) for i, k in enumerate("xxxxy")]
        tags = [dict(group=i, fold=int(i == 3)) for i in range(5)]
        self.assertEqual(donor_index(rows, tags), [1, 2, 0, -1, -1])
        self.assertEqual(flags("Leftmost, Raised"), ["position", "vertical"])
        self.assertFalse(flags("updated"))
        tags[0]["group"] = 1
        with self.assertRaises(ValueError):
            donor_index(rows, tags)
