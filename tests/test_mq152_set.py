"""Run test_mq152_set via unittest on synthetic candidates and CPU tensors.

Checks input isolation, exchange symmetry, losses and temporary checkpoint files.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq152_inputs as inputs

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import mq152_gpu as gpu
    import mq152_net as net


class CandidateInputs(unittest.TestCase):
    def test_relative_excludes_self_and_distinguishes_peers(self):
        moves = [(0, -1), (0, 1), (1, -1), (2, -1)]
        x = np.array([[10.], [7.], [2.], [4.]])
        result = inputs.relative(moves, x)
        np.testing.assert_allclose(result[0], [3, 3, 7, 6])
        np.testing.assert_allclose(result[1], [-3, -3, 0, 0])
        np.testing.assert_allclose(result[2], [0, 0, -5, -8])
        order = [3, 1, 0, 2]
        np.testing.assert_allclose(inputs.relative([moves[i] for i in order], x[order]), result[order])
        with self.assertRaisesRegex(ValueError, "candidate identity"):
            inputs.relative(moves[:1]*2, x[:2])

    def test_unlabelled_panel_preserves_ids_base_and_mask(self):
        one = dict(hands=[[0, 0, 1, 1], [3, 3, 4, 4]], base=[0, 1],
                   boxes=[[1, 1, 2, 2]], votes=[-1], scores=[.6])
        two = dict(one, base=[1, -1], boxes=one["boxes"]+[[2, 2, 3, 3]],
                   votes=[-1, 1], scores=[.6, .8])
        z = inputs.actions([one, dict(one, hands=[]), two])
        self.assertEqual(set(z), {"moves", "ids", "x", "mask", "extra"})
        np.testing.assert_array_equal(z["ids"], [0, 2])
        np.testing.assert_array_equal(z["moves"][:, 0], [one["base"], two["base"]])
        np.testing.assert_array_equal(z["mask"], [[1, 1, 0, 0], [1, 1, 1, 1]])

    def test_one_person_cannot_cross_folds(self):
        x = dict(hands=[[0, 0, 1, 1], [3, 3, 4, 4]], base=[0, -1],
                 boxes=[[1, 1, 2, 2]], votes=[-1], scores=[.6])
        refs = [dict(group=i, fold=i % 4, valid=[1], overlap=[.5]) for i in range(23)]
        refs.append(dict(refs[0], fold=1))
        with self.assertRaisesRegex(ValueError, "VISOR"):
            inputs.actions([x]*len(refs), refs)


@unittest.skipIf(torch is None, "PyTorch optional for CPU replay")
class CandidateNetworks(unittest.TestCase):
    def test_statistics_use_real_candidates_only(self):
        x = torch.tensor([[[1., 7.], [3., 7.], [99., 0.]]])
        m, s = net.standardize(x, torch.tensor([[True, True, False]]))
        torch.testing.assert_close(m, torch.tensor([2., 7.]))
        torch.testing.assert_close(s, torch.ones(2))

    def test_valid_scores_follow_swaps_and_decisions_do_not(self):
        x = torch.tensor([[[1., 0., 1.], [0., 2., 3.]]])
        mask = torch.ones((1, 2), dtype=torch.bool)
        padded = torch.cat([x.flip(1), torch.full_like(x[:, :1], float("nan"))], 1)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(152)
            for arch in ("MLP", "Set"):
                for task in ("visor", "mirror"):
                    with self.subTest(arch=arch, task=task):
                        head = net.Head(3, task, arch).eval()
                        original = head(x, mask)
                        result = head(padded, torch.tensor([[True, True, False]]))
                        if task == "visor":
                            self.assertTrue(torch.isneginf(result[0, 2]))
                            torch.testing.assert_close(result[:, :2], original.flip(1))
                        else:
                            self.assertEqual(result.shape, (1, 3))
                            torch.testing.assert_close(result, original)

    def test_pair_weights_balance_rows_and_ignore_unanswerable_examples(self):
        y = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 0], [0]*4, [1]*4], dtype=torch.bool)
        mask = torch.ones_like(y)
        mask[1, 2:] = False
        pairs = net.pairs(y, mask)
        i, pos, neg, weight = pairs
        self.assertEqual(set(zip(i.tolist(), pos.tolist(), neg.tolist())),
                         {(0, 0, 2), (0, 0, 3), (0, 1, 2), (0, 1, 3), (1, 0, 1)})
        torch.testing.assert_close(weight[i == 0], torch.full((4,), .125))
        torch.testing.assert_close(weight[i == 1], torch.tensor([.5]))
        scores = torch.zeros_like(y, dtype=torch.float32, requires_grad=True)
        loss = net.joint_loss(scores, pairs)
        self.assertAlmostEqual(loss.item(), np.log(2.), places=6)
        loss.backward()
        torch.testing.assert_close(scores.grad, torch.tensor([[-.125, -.125, .125, .125],
                                                             [-.25, .25, 0., 0.], [0.]*4, [0.]*4]))
        with self.assertRaisesRegex(ValueError, "no training preferences"):
            net.pairs(y[2:], mask[2:])

    def test_switch_ties_have_no_gradient_and_models_have_equal_weight(self):
        delta = torch.tensor([[1., -1., 0.], [0., 1., -1.]])
        scores = torch.zeros_like(delta, requires_grad=True)
        loss = net.switch_loss(scores, delta)
        self.assertAlmostEqual(loss.item(), np.log(2.), places=6)
        loss.backward()
        torch.testing.assert_close(scores.grad, torch.tensor([[-2., 1., 0.], [0., -1., 2.]])/12.)

    def test_checkpoint_digest_and_round_trip(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"step-016-1.pt"
            state = dict(head="test", stamp="toy", step=16, params=torch.arange(4))
            gpu.save_checkpoint(path, state)
            self.assertFalse(path.with_suffix(".tmp").exists())
            marker = json.loads(path.with_suffix(".json").read_text())["sha"]
            self.assertEqual(gpu.digest(path), marker)
            restored = torch.load(path, map_location="cpu", weights_only=True)
            torch.testing.assert_close(restored.pop("params"), state.pop("params"))
            self.assertEqual(restored, state)
            with path.open("ab") as f:
                f.write(b"changed")
            self.assertNotEqual(gpu.digest(path), marker)
