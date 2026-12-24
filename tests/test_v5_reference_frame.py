"""CPU-only synthetic tests for the V5 head and paired training objectives.

Run with PYTHONPATH=src python -B -m unittest discover -s tests -p test_v5_reference_frame.py.
No model weights, network access or dataset files are required.
"""

import unittest

import torch
import torch.nn.functional as F

from mirrorframe.reference_frame_v5 import FrameHead, LOGIT_SCALE, logits, loss_terms


class FrameTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(71)
        self.features = torch.randn(3, 2, 4, 11, generator=rng)
        self.d = torch.tensor([[[0.6, 0.8], [-0.8, 0.6]]]).expand(3, -1, -1)
        self.f = torch.eye(2).expand(3, -1, -1)
        # d is the first letter and f the second. Positive x is right for +z.
        self.y = torch.tensor([[[1, 1, 0, 1], [0, 1, 0, 0]]]).expand(3, -1, -1)
        self.ideal = torch.stack((self.d[:, [0, 0, 1, 1]], self.f[:, [0, 1, 0, 1]]), -2)
        self.ideal = self.ideal[:, None].expand(-1, 2, -1, -1, -1)

    def test_independent_features_and_float_output(self):
        head = FrameHead(11, hidden=13)
        x = self.features.bfloat16()
        state = head(x)
        self.assertEqual(state.shape, (3, 2, 4, 2, 2))
        self.assertEqual(state.dtype, torch.float32)
        torch.testing.assert_close(state.norm(dim=-1), torch.ones(3, 2, 4, 2))
        torch.testing.assert_close(head(x[1, 0, 2]), state[1, 0, 2])
        self.assertEqual(head(x.unsqueeze(0)).shape, (1, 3, 2, 4, 2, 2))
        other = x.clone()
        other[1, 0, 2].neg_()
        changed = logits(head(other)) - logits(state)
        changed[1, 0, 2] = 0
        self.assertEqual(torch.count_nonzero(changed).item(), 0)

    def test_projection_signs_and_perfect_roles(self):
        expected = torch.tensor([[.6, .8, -.8, .6], [-.8, .6, -.6, -.8]])
        torch.testing.assert_close(logits(self.ideal)[0], LOGIT_SCALE * expected)
        self.assertTrue(torch.equal((logits(self.ideal) > 0).long(), self.y))
        reverse = self.ideal.clone()
        reverse[..., 1, :].neg_()
        torch.testing.assert_close(logits(reverse), -logits(self.ideal))
        terms = loss_terms(self.ideal, self.d, self.f, self.y)
        self.assertEqual(terms['geometry'].item(), 0)
        self.assertEqual(terms['consistency'].item(), 0)
        torch.testing.assert_close(terms['answer'], terms['interchange'])

    def test_exchange_uses_complementary_sources(self):
        # All states differ, so a no-op or transposed swap cannot pass.
        s = F.normalize(self.features[..., :4].reshape(3, 2, 4, 2, 2), dim=-1)
        crossed = torch.empty_like(s)
        for target, (d_slot, f_slot) in enumerate([(1, 2), (0, 3), (3, 0), (2, 1)]):
            crossed[:, :, target, 0] = s[:, :, d_slot, 0]
            crossed[:, :, target, 1] = s[:, :, f_slot, 1]
        terms = loss_terms(s, self.d, self.f, self.y.float())
        expected = F.binary_cross_entropy_with_logits(logits(crossed), self.y.float())
        torch.testing.assert_close(terms['interchange'], expected)
        self.assertGreater(terms['consistency'].item(), 0)

    def test_relabeling_either_factor_preserves_all_losses(self):
        state = F.normalize(self.features[..., :4].reshape(3, 2, 4, 2, 2), dim=-1)
        original = loss_terms(state, self.d, self.f, self.y)
        for order, d, f in [([2, 3, 0, 1], self.d.flip(1), self.f),
                            ([1, 0, 3, 2], self.d, self.f.flip(1))]:
            changed = loss_terms(state[:, :, order], d, f, self.y[:, :, order])
            for key in original:
                torch.testing.assert_close(changed[key], original[key])

    def test_cross_axis_disagreement_is_penalized(self):
        s = self.ideal.clone()
        s[:, 1].neg_()  # Both signs invert together, preserving each answer.
        torch.testing.assert_close(logits(s), logits(self.ideal))
        terms = loss_terms(s, self.d, self.f, self.y)
        self.assertGreater(terms['consistency'].item(), 0)
        self.assertGreater(terms['geometry'].item(), 0)

    def test_gradients_reach_head_and_features(self):
        head = FrameHead(11)
        features = self.features.requires_grad_()
        terms = loss_terms(head(features), self.d, self.f, self.y)
        self.assertEqual(set(terms), {'answer', 'geometry', 'interchange', 'consistency'})
        for loss in terms.values():
            self.assertEqual(loss.shape, ())
            grad, = torch.autograd.grad(loss, features, retain_graph=True)
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.abs().sum().item(), 0)
        sum(terms.values()).backward()
        for p in head.parameters():
            self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_zero_state_is_neutral_and_finite(self):
        head = FrameHead(11)
        with torch.no_grad():
            for p in head.parameters():
                p.zero_()
        state = head(self.features)
        torch.testing.assert_close(logits(state), torch.zeros_like(self.y, dtype=torch.float))
        terms = loss_terms(state, self.d, self.f, self.y)
        self.assertTrue(all(t.isfinite() for t in terms.values()))
        self.assertEqual(terms['geometry'].item(), 1)
        sum(terms.values()).backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in head.parameters()))

    def test_malformed_batches_reject_broadcast(self):
        with self.assertRaises(ValueError):
            logits(self.ideal[:, :, :3])
        with self.assertRaises(ValueError):
            loss_terms(self.ideal, self.d[:1], self.f, self.y)
        with self.assertRaises(ValueError):
            loss_terms(self.ideal, self.d, self.f, self.y[:, :1])
