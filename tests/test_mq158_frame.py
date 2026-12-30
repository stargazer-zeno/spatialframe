"""CPU checks for the MQ158 view constraints and isolation of the training fold.

python -B -m unittest discover -s tests -p 'test_mq158_frame.py' -v
"""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq158_kernel as kernel

PERM = ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))


class Frames(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(22).normal(size=(4, 16, 9))
        self.train = np.arange(16) % 4 != 0
        self.k = kernel.build(self.x, self.train)

    def test_axes_and_inverse(self):
        components = kernel.decompose(self.x)
        np.testing.assert_allclose(sum(components.values()), self.x[0], atol=1e-13)
        for j, perm in enumerate(PERM):
            changed = kernel.decompose(self.x[list(perm)])
            for a, key in zip("EXPY", ("even", "axis_X", "body", "axis_Y")):
                sign = 1 if key == "even" else kernel.SIGNS[key][j]
                np.testing.assert_allclose(changed[a], sign*components[a], atol=1e-13)

    def test_psd_unit_training_trace(self):
        for name, k in self.k.items():
            self.assertAlmostEqual(k.diagonal()[self.train].mean(), 1., msg=name)
            self.assertGreater(np.linalg.eigvalsh(k).min(), -1e-10, name)

    def test_no_other_held_row_affects_query(self):
        changed = self.x.copy()
        changed[:, 0, :] *= 500
        for name, k in kernel.build(changed, self.train).items():
            np.testing.assert_allclose(k[1:, 1:], self.k[name][1:, 1:], err_msg=name)

    def test_tensor_product(self):
        z = kernel.decompose(self.x)
        prod = np.einsum('ij,ik->ijk', z['X'], z['Y']).reshape(16, -1)
        np.testing.assert_allclose(kernel.unit(prod@prod.T, self.train), self.k['XY'], atol=1e-13)

    def test_query_symmetry_and_projection(self):
        r = np.ix_(~self.train, self.train)
        terms = []
        for j, perm in enumerate(PERM):
            x = self.x.copy()
            x[:, ~self.train] = self.x[list(perm)][:, ~self.train]
            z = kernel.build(x, self.train)
            for t in (*kernel.ODD, "axis_X", "axis_Y"):
                signs = kernel.SIGNS[t if t.startswith("axis") else "body"]
                np.testing.assert_allclose(z[t][r], signs[j]*self.k[t][r], atol=1e-13)
            terms.append(kernel.SIGNS["body"][j]*z["split2"][r]/4)
        a = self.k["split"]
        s = (a*a).diagonal()[self.train].mean()
        raw = self.k["P"]/8+(self.k["E"]*self.k["P"]+self.k["X"]*self.k["Y"])/(16*s)
        np.testing.assert_allclose(sum(terms), raw[r], atol=1e-13)
        np.testing.assert_allclose(kernel.unit(raw, self.train), self.k["projected"])

    def test_constant_rejected(self):
        with self.assertRaises(ValueError):
            kernel.build(np.ones_like(self.x), self.train)

    def test_original_regression(self):
        import torch
        from mq16_fit import ridge
        train = self.train
        y = np.where(np.arange(train.sum()) % 3, 1., -1.)
        w, b = ridge(self.x[0, train], y)
        views = torch.as_tensor(self.x)
        m = torch.as_tensor(train)
        _, result = kernel.fold(views, m, torch.as_tensor(y))
        np.testing.assert_allclose(result["native"].numpy(), self.x[0, ~train]@w+b, atol=1e-12)
        with self.assertRaises(ValueError):
            kernel.fold(views, m, torch.ones(len(m)))
