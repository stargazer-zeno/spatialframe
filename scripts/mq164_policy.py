"""MQ164 candidate swaps and matched controls. Called by mq164_lock.

All indices refer to one panel's frozen dual-wrist rows. No outcome inputs.
"""
import numpy as np
from mq77_policy import require, sign

SEED, DRAWS = 20261230, 2048
RANKS = ("magnitude", "position", "center", "spread", "random")
ARMS = ("base", "crop", "stable", "replace", *RANKS, "rotate", "matched", "shuffle_gap")


def comparison(c, repeat):
    """C_raw already has its second arrangement flipped back to candidate B."""
    require(c.shape == repeat.shape == (len(c), 2, 2) and np.isfinite([c, repeat]).all(),
            "view shapes")
    ab, reverse = c.mean(2).T
    ba = -reverse
    aa, bb = repeat.mean(2).T
    f, s = (ab-ba)/2, (ab+ba)/2
    t = sign(f)
    mu, gap = (aa+bb)/2, abs(aa-bb)/2
    value = abs(f)-abs(s-mu)-gap
    moves = np.stack([ab-aa, bb-ba, ab-bb, aa-ba], 1)*t[:, None]
    accept = moves.min(1) > 1e-12
    live = t != 0
    np.testing.assert_allclose(moves.min(1)[live], value[live], atol=1e-12, rtol=1e-12)
    # Evaluate the strict boundary by direct subtractions, avoiding cancellation
    # in the equivalent midpoint expression near the 1e-12 cutoff.
    value = np.minimum(np.minimum(aa, bb)-np.minimum(ab, ba),
                       np.maximum(ab, ba)-np.maximum(aa, bb))
    require(np.array_equal(accept, value > 1e-12), "threshold drift")
    return dict(t=t, f=f, s=s, mu=mu, gap=gap, score=value, accept=accept,
                ab=ab, ba=ba, aa=aa, bb=bb,
                stable=sign(ab)*sign(ba) == -1)


def top(mask, score, quota):
    """Stable in original row order, including at a tied budget boundary."""
    ix = np.flatnonzero(mask)
    require(mask.dtype == bool and 0 <= quota <= len(ix) and
            score.shape == mask.shape and np.isfinite(score).all(), "rank inputs")
    result = np.zeros_like(mask)
    result[ix[np.argsort(-score[ix], kind="stable")[:quota]]] = True
    return result


def rotations(group, rng, draws):
    """A fixed rotation and random cycles, never reassigned across a group."""
    n = len(group)
    fixed = np.arange(n)
    donor = np.tile(fixed, (draws, 1))
    for g in np.unique(group):
        pos = np.flatnonzero(group == g)
        if len(pos) > 1:
            fixed[pos] = np.roll(pos, -1)
            orders = rng.permuted(np.broadcast_to(pos, (draws, len(pos))), axis=1)
            np.put_along_axis(donor, orders, np.roll(orders, -1, axis=1), axis=1)
    mobile = fixed != np.arange(n)
    require(np.all((donor != np.arange(n)) == mobile[None, :]) and
            np.all(group[donor] == group) and np.all(np.sort(donor, axis=1) == np.arange(n)),
            "permutation")
    return fixed, donor, mobile


def scramble(v, pool, group, rng, draws=DRAWS, gap_only=False):
    """Variable threshold and fixed-quota permutations plus exact marginal rates."""
    n = len(pool)
    order, donor, mobile = rotations(group, rng, draws)
    ab, ba = v["ab"][:, None], v["ba"][:, None]
    if gap_only:
        center = v["mu"][:, None]
        a, b = center-v["gap"], center+v["gap"]
    else:
        a, b = v["aa"], v["bb"]
    score = np.minimum(np.minimum(a, b)-np.minimum(ab, ba),
                       np.maximum(ab, ba)-np.maximum(a, b))
    np.testing.assert_allclose(score.diagonal(), v["score"], atol=1e-12)
    allowed = (group[:, None] == group[None, :]) & (~np.eye(n, dtype=bool) | ~mobile[:, None])
    valid = (score > 1e-12) & pool[:, None]
    current = pool & v["accept"]
    chance = (valid & allowed).sum(1)/allowed.sum(1)
    fixed = valid[np.arange(n), order]
    mobile_pool = np.flatnonzero(pool & mobile)
    quota = int(current[mobile_pool].sum())
    grid = score[np.arange(n), donor]
    threshold = (grid > 1e-12) & pool[None, :]
    matched = np.tile(current, (draws, 1))
    ranks = np.argsort(-grid[:, mobile_pool], axis=1, kind="stable")
    matched[:, mobile_pool] = False
    matched[np.arange(draws)[:, None], mobile_pool[ranks[:, :quota]]] = True
    require(np.all(matched.sum(1) == current.sum()) and
            np.all(threshold[:, ~mobile] == current[~mobile]), "fixed choices")
    return dict(fixed=fixed, chance=chance, threshold=threshold, quota=matched,
                mobile=mobile, rotate=order, donor=donor.astype(np.int32))


def decide(c, repeat, h, base, group, stream):
    n = len(c)
    require(h.shape == base.shape == group.shape == (n,) and np.all(abs(h) == 1)
            and np.all(abs(base) == 1), "dual support")
    v = comparison(c, repeat)
    crop = h*v["t"]
    require(np.all(abs(crop) == 1), "unresolved crop requires separate accounting")
    pool = crop*base == -1
    take = pool & v["accept"]
    k = int(sum(take))
    rng = np.random.default_rng([SEED, stream, 0])
    mag, offset, mu, gap = abs(v["f"]), v["s"], v["mu"], v["gap"]
    rank = dict(magnitude=mag, position=mag-abs(offset), center=mag-abs(offset-mu),
                spread=mag-abs(offset)-gap, random=rng.random(n))
    require(np.array_equal(top(pool, v["score"], k), take), "quota reconstruction")
    masks = dict(base=np.zeros(n, bool), crop=pool, stable=pool & v["stable"], replace=take)
    masks.update({key: top(pool, val, k) for key, val in rank.items()})
    banks = {}
    for i, name in enumerate(("rotate", "matched", "shuffle_gap")):
        gen = np.random.default_rng([SEED, stream, i+1])
        bins = group if name == "matched" else np.zeros(n, int)
        b = scramble(v, pool, bins, gen, gap_only=name == "shuffle_gap")
        masks[name] = b["fixed"]
        banks[name] = b
    require(set(masks) == set(ARMS), "decision names")
    votes = {key: np.where(m, crop, base) for key, m in masks.items()}
    return votes, banks
