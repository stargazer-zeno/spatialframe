"""Train a finite-action residual answer policy from supplied paired examples.

fit takes lists of per-question parent logits, per-option feature vectors, and
zero-based training answers. Source groups are for the caller's data split.
Each real choice is a bandit action. RL samples from the current answer policy
and CE uses the same rows, initialization, features and optimizer schedule.
The module does not read data or change the upstream model or routing policy.
"""

from dataclasses import dataclass
import hashlib

import numpy as np


SEEDS = (20261125, 20261126, 20261127)
EPOCHS = 8
BATCH = 32
DRAWS = 8
LR = 0.02
KL = 0.02
L2 = 0.01


def _question(base, features, dim=None):
    logits = np.asarray(base, dtype=np.float64)
    x = np.asarray(features, dtype=np.float64)
    if logits.ndim != 1 or len(logits) not in (2, 4):
        raise ValueError("Each question must have two or four parent logits")
    if x.ndim != 2 or x.shape[0] != len(logits) or x.shape[1] == 0:
        raise ValueError("Supply one nonempty feature vector per option")
    if dim is not None and x.shape[1] != dim:
        raise ValueError("Inconsistent feature dimensions")
    if not np.isfinite(logits).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite parent logits or features")
    return logits, x - x.mean(axis=0)


def _batch_policy(logits, mask):
    # Store zeros in masked log-p slots so products with zero mass are finite.
    largest = np.where(mask, logits, -np.inf).max(axis=1, keepdims=True)
    shifted = np.where(mask, logits - largest, -np.inf)
    log_z = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    logp = np.where(mask, shifted - log_z, 0.0)
    return np.where(mask, np.exp(logp), 0.0), logp


def _pack(bases, features, labels):
    n = len(bases)
    if not n or len(features) != n or len(labels) != n:
        raise ValueError("Base logits, option features and gold must have equal nonzero length")
    dim = _question(bases[0], features[0])[1].shape[1]
    base = np.zeros((n, 4))
    x = np.zeros((n, 4, dim))
    mask = np.zeros((n, 4), dtype=bool)
    y = np.empty(n, dtype=np.int64)
    for i, (b, v, label) in enumerate(zip(bases, features, labels)):
        logits, centered = _question(b, v, dim)
        if isinstance(label, (bool, np.bool_)) or not isinstance(label, (int, np.integer)) or not 0 <= label < len(b):
            raise ValueError("Training gold must index a real option")
        mask[i, :len(b)] = True
        base[i, :len(b)] = logits
        x[i, :len(b)] = centered
        y[i] = label
    # Every question contributes one squared norm, independent of option count.
    scale = np.sqrt((np.square(x).sum(axis=1) / mask.sum(axis=1)[:,None]).mean(axis=0))
    scale[scale <= 1e-12] = 1.0
    if not np.isfinite(scale).all():
        raise ValueError("Nonfinite training-only feature scales")
    return base, x / scale, mask, y, scale


@dataclass(frozen=True)
class Head:
    scale: tuple
    weights: tuple

    def __post_init__(self):
        s, w = np.asarray(self.scale), np.asarray(self.weights)
        if s.ndim != 1 or s.size == 0 or s.shape != w.shape:
            raise ValueError("Head scale and weight shapes differ")
        if not np.isfinite(s).all() or not np.isfinite(w).all() or np.any(s <= 0):
            raise ValueError("Invalid head values")

    def logits(self, parent_logits, features):
        base, x = _question(parent_logits, features, len(self.scale))
        result = base + (x / self.scale) @ self.weights
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite adjusted logits")
        return result

    def probabilities(self, parent_logits, features):
        scores = self.logits(parent_logits, features)
        p = np.exp(scores - np.max(scores))
        return p / p.sum()

    def to_dict(self):
        return dict(schema="native_outcome_head_v1", scale=list(self.scale), weights=list(self.weights))

    @classmethod
    def from_dict(cls, data):
        if set(data) != {"schema", "scale", "weights"} or data["schema"] != "native_outcome_head_v1":
            raise ValueError("Unknown answer head serialization")
        return cls(tuple(map(float, data["scale"])), tuple(map(float, data["weights"])))


@dataclass
class Trace:
    metadata: dict
    steps: list

    def summary(self):
        return self.metadata.copy()

    def to_dict(self):
        return dict(metadata=self.summary(), steps=self.steps)


def _draw_counts(p, mask, gold, rng):
    """Inverse-CDF categorical samples for each question from actual unrounded p."""
    if np.any(p[~mask]) or not np.allclose(p.sum(axis=1), 1., rtol=0, atol=1e-12):
        raise ValueError("Invalid action distribution")
    cdf = np.cumsum(p, axis=1)
    # The final real option owns the upper endpoint, even under rounding.
    cdf[np.arange(len(p)), mask.sum(axis=1)-1] = 1.
    cdf[~mask] = 1.
    u = rng.random((len(p), DRAWS))
    actions = (u[:, :, None] >= cdf[:, None, :]).sum(axis=2)
    if not mask[np.arange(len(p))[:, None], actions].all():
        raise ValueError("Sampled padded option")
    counts = (actions[:, :, None] == np.arange(p.shape[1])).sum(axis=1)
    rewards = actions == gold[:, None]
    return actions, counts, rewards


def _policy_loss_derivative(p, gold, counts):
    """REINFORCE negative-reward derivative w.r.t. logits, taking p(gold) as a fixed baseline."""
    correct = np.arange(p.shape[1])[None, :] == gold[:, None]
    advantages = correct.astype(float) - p[np.arange(len(p)), gold, None]
    weighted = counts * advantages / DRAWS
    return p * weighted.sum(axis=1, keepdims=True) - weighted


def fit(base_logits, features, train_gold, *, method, seed, source_groups=None,
        on_step=None, keep_steps=True):
    """Fit a zero-initialized residual head; optional callback receives each full step record.

    With keep_steps=False, step records can be streamed via on_step without being
    held in memory. Any supplied source_groups are validated for length only.
    """
    method = method.upper()
    if method not in ("RL", "CE") or seed not in SEEDS:
        raise ValueError("Use a registered arm and seed")
    n = len(base_logits)
    if source_groups is not None and len(source_groups) != n:
        raise ValueError("Wrong source-group count")
    base, x, mask, gold, scale = _pack(base_logits, features, train_gold)
    _, log_ref = _batch_policy(base, mask)
    w = np.zeros(x.shape[2])
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    # Separate streams ensure that sampling never changes the RL/CE question order.
    order_seed, draw_seed = np.random.SeedSequence(seed).spawn(2)
    order_rng, draw_rng = np.random.default_rng(order_seed), np.random.default_rng(draw_seed)
    order_hash = hashlib.sha256()
    updates = draws = rewarded = changed = 0
    steps = []
    for epoch in range(1, EPOCHS+1):
        order = order_rng.permutation(n)
        order_hash.update(order.astype("<i8").tobytes())
        for offset in range(0,n,BATCH):
            idx = order[offset:offset+BATCH]
            xb, valid, y = x[idx], mask[idx], gold[idx]
            p, logp = _batch_policy(base[idx] + xb @ w, valid)
            log_ratio = logp - log_ref[idx]
            kl = (p * log_ratio).sum(axis=1, keepdims=True)
            kl_d = p * (log_ratio - kl)
            local = np.arange(len(idx))
            rec = None
            if keep_steps or on_step is not None:
                rec = dict(epoch=epoch, step=updates+1, rows=idx.tolist(),
                           probabilities=[a[m_].tolist() for a,m_ in zip(p,valid)],
                           gold_probabilities=p[local,y].tolist(), mean_kl=float(kl.mean()),
                           weights_before=w.tolist())
            if method == "RL":
                actions, counts, rewards = _draw_counts(p, valid, y, draw_rng)
                d = _policy_loss_derivative(p, y, counts)
                draws += rewards.size
                rewarded += int(rewards.sum())
                if rec is not None:
                    rec.update(actions=actions.tolist(), counts=[c[m_].tolist() for c,m_ in zip(counts,valid)],
                               reward_bits=rewards.astype(int).tolist())
            else:
                d = p.copy()
                d[local,y] -= 1.
            task_grad = np.einsum("bk,bkf->f", d, xb) / len(idx)
            kl_grad = np.einsum("bk,bkf->f", kl_d, xb) / len(idx)
            grad = task_grad + KL * kl_grad + L2 * w
            updates += 1
            m = 0.9*m + 0.1*grad
            v = 0.999*v + 0.001*np.square(grad)
            delta = -LR * (m / (1-0.9**updates)) / (np.sqrt(v / (1-0.999**updates)) + 1e-8)
            w += delta
            if not np.isfinite(w).all():
                raise ArithmeticError("Nonfinite bandit head")
            changed += int(np.any(delta != 0))
            if rec is not None:
                rec.update(task_grad=task_grad.tolist(), kl_grad=kl_grad.tolist(), gradient=grad.tolist(),
                           weights_after=w.tolist(), delta_l2=float(np.linalg.norm(delta)))
                if keep_steps:
                    steps.append(rec)
                if on_step is not None:
                    on_step(rec)
    meta = dict(arm=method, seed=int(seed), n=n, epochs=EPOCHS, batch=BATCH, draws_per_question=DRAWS if method=="RL" else 0,
                lr=LR, kl=KL, l2=L2, updates=updates, changed_updates=changed, sampled_answers=draws,
                correct_samples=rewarded, order_sha256=order_hash.hexdigest(),
                initial_weight_l2=0.0, final_weight_l2=float(np.linalg.norm(w)),
                initial_argmax_matches=int(np.sum(np.argmax(np.where(mask,base,-np.inf), axis=1)
                            == np.argmax(np.where(mask,base + x @ np.zeros_like(w),-np.inf), axis=1))))
    return Head(tuple(map(float,scale)), tuple(map(float,w))), Trace(meta, steps)
