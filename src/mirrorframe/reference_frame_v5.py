"""Independent question features -> relative direction, heading and answer logits.

V5 callers apply FrameHead to each feature, then use logits on a batch [..., 2, 4,
2, 2]. The axes are front/right, AA/AB/BA/BB, direction/heading, x/z. In AB,
the displacement is from A and the heading from B. Only loss_terms exchanges
predictions across questions. Neither the head nor logits sees paired answers.
"""

import torch
from torch import Tensor, nn
import torch.nn.functional as F


LOGIT_SCALE = 5.0
_EPS = 1e-6


class FrameHead(nn.Module):
    """Map [..., in_features] to two normalized float32 vectors per question."""

    def __init__(self, in_features: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, features: Tensor) -> Tensor:
        # Frozen backbone features may be bf16 while this head trains in fp32.
        raw = self.net(features.to(dtype=self.net[0].weight.dtype))
        vectors = raw.float().unflatten(-1, (2, 2))
        # A zero prediction carries no directional evidence.
        return F.normalize(vectors, dim=-1, eps=_EPS)


def logits(state: Tensor) -> Tensor:
    """Signed front and right scores for the corresponding independent questions."""
    if state.shape[-4:] != (2, 4, 2, 2):
        raise ValueError("expected state [..., 2 axes, 4 questions, 2 vectors, 2 coordinates]")
    d, f = state.float().unbind(-2)
    front = (d[..., 0, :, :] * f[..., 0, :, :]).sum(-1)
    dx, dz = d[..., 1, :, :].unbind(-1)
    fx, fz = f[..., 1, :, :].unbind(-1)
    return LOGIT_SCALE * torch.stack((front, dx * fz - dz * fx), dim=-2)


def loss_terms(state: Tensor, d: Tensor, f: Tensor, y: Tensor) -> dict[str, Tensor]:
    """Return four unweighted, batch-mean training losses.

    d and f have shape [..., 2 choices, 2 coordinates]. y has shape [..., 2, 4]
    and encodes front/right as 1. The consistency term compares all four
    estimates of each fixed factor across both axes and both nuisance choices.
    """
    scores = logits(state)
    expected = scores.shape[:-2] + (2, 2)
    if d.shape != expected or f.shape != expected or y.shape != scores.shape:
        raise ValueError("direction, heading or label dimensions do not match state")
    y = y.float()
    # [batch..., axis, displacement index, heading index, coordinate]
    pd, pf = state.float().unflatten(-3, (2, 2)).unbind(-2)
    td = F.normalize(d.float(), dim=-1, eps=_EPS)[..., None, :, None, :]
    tf = F.normalize(f.float(), dim=-1, eps=_EPS)[..., None, None, :, :]
    alignment = ((pd * td).sum(-1) + (pf * tf).sum(-1)) * 0.5

    # For target (i,j) take d(i,1-j) and f(1-i,j). Thus AB and BA supervise
    # recompositions of AA and BB, and conversely. Never reuse the target state.
    exchanged = torch.stack((pd.flip(-2), pf.flip(-3)), dim=-2).flatten(-4, -3)
    centered_d = pd - pd.mean(dim=(-4, -2), keepdim=True)
    centered_f = pf - pf.mean(dim=(-4, -3), keepdim=True)
    consistency = 0.5 * (centered_d.square().sum(-1).mean() +
                         centered_f.square().sum(-1).mean())
    return {
        "answer": F.binary_cross_entropy_with_logits(scores, y),
        "geometry": (1.0 - alignment).clamp_min(0).mean(),
        "interchange": F.binary_cross_entropy_with_logits(logits(exchanged), y),
        "consistency": consistency,
    }
