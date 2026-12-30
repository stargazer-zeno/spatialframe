"""Permutation-aware neural blocks and losses for the MQ152 GPU pilot.

Called by mq152_gpu on sealed training-side candidates or by synthetic tests.
Never pool padded candidates or assign a target to an unanswerable row.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def standardize(x, mask):
    real = x[mask].double()
    m, s = real.mean(0), real.std(0, unbiased=False)
    return m.float(), torch.where(s < 1e-6, torch.ones_like(s), s).float()


class Interaction(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)

    def forward(self, x, mask):
        n, length, width = x.shape
        q, k, v = self.qkv(x).reshape(n, length, 3, 2, width//2).permute(2, 0, 3, 1, 4)
        logits = q@k.transpose(-1, -2)/math.sqrt(width//2)
        weights = logits.masked_fill(~mask[:, None, None, :], -torch.inf).softmax(-1)
        mixed = (weights@v).transpose(1, 2).reshape(n, length, width)
        return self.out(mixed)


class Head(nn.Module):
    def __init__(self, dim, task, arch, width=32):
        super().__init__()
        if task not in ("visor", "mirror") or arch not in ("MLP", "Set") or width % 2:
            raise ValueError("model specification")
        self.task, self.arch = task, arch
        self.embed = nn.Sequential(nn.Linear(dim, width), nn.GELU())
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, 3 if task == "mirror" else 1)
        self.block = (Interaction(width) if arch == "Set" else nn.Sequential(
            nn.Linear(width, 2*width), nn.GELU(), nn.Linear(2*width, width)))

    def forward(self, x, mask):
        h = self.embed(x.masked_fill(~mask[..., None], 0.))
        z = self.norm(h)
        h = h+(self.block(z, mask) if self.arch == "Set" else self.block(z))
        if self.task == "mirror":
            pooled = h.masked_fill(~mask[..., None], 0.).sum(1)/mask.sum(1, keepdim=True)
            return self.readout(pooled)
        return self.readout(h).squeeze(-1).masked_fill(~mask, -torch.inf)


def pairs(y, mask):
    i, pos, neg = (y[:, :, None] & ~y[:, None, :] & mask[:, :, None] & mask[:, None, :]).nonzero(as_tuple=True)
    count = torch.bincount(i, minlength=len(y))
    if not len(i):
        raise ValueError("no training preferences")
    return i, pos, neg, 1./(count[i]*(count > 0).sum()).float()


def joint_loss(scores, indices):
    i, pos, neg, w = indices
    return (F.softplus(scores[i, neg]-scores[i, pos])*w).sum()


def switch_loss(scores, delta):
    valid = delta.ne(0)
    return ((F.softplus(-scores*delta)*valid).sum(0)/valid.sum(0).clamp_min(1)).mean()
