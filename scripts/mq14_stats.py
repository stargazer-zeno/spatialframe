"""MQ14 paired statistics for the scoring caller. No file or model access.

summarize takes semantic scores, targets, cluster IDs, method arms and the
single-view scores. It returns JSON-native counts and equal-cluster estimates.
Rates and rate differences are fractions unless a key ends in _pp.
"""
import numpy as np

SEED = 20261225
VARIANTS = ("full", "roll", "swap")


def _decide(z):
    """A tied top score cannot count as a correct or consistent prediction."""
    k = z.argmax(axis=-1)
    tied = (z == z.max(axis=-1, keepdims=True)).sum(axis=-1) != 1
    return np.where(tied, -1, k)


class _Clusters:
    """Preserve every within-cluster pairing, even with unequal group counts."""

    def __init__(self, labels, n):
        labels = np.asarray(labels)
        if (n < 1 or labels.shape != (n,) or labels.dtype.kind not in "iu"
                or not np.array_equal(np.unique(labels), np.arange(len(np.unique(labels))))):
            raise ValueError("expected consecutive zero-based cluster IDs")
        self.index = labels.astype(int)
        self.sizes = np.bincount(self.index)
        k = len(self.sizes)
        self.draws = np.random.default_rng(SEED).integers(0, k, size=(10000, k))

    def means(self, values):
        a = np.asarray(values, dtype=np.float64)
        if a.shape[0] != len(self.index) or not a.size or not np.isfinite(a).all():
            raise ValueError("missing or invalid paired observations")
        per_group = a.reshape(len(self.index), -1).mean(axis=1)
        return np.bincount(self.index, weights=per_group) / self.sizes

    def paired(self, values):
        z = self.means(values)
        lo, hi = np.percentile(z[self.draws].mean(axis=1), [2.5, 97.5])
        return dict(mean=float(z.mean()), ci=[float(lo), float(hi)],
                    wins=int((z > 0).sum()), ties=int((z == 0).sum()),
                    losses=int((z < 0).sum()))


def _background(original, target):
    """MQ13 background proxy L(v+1), where v indexes the *original* camera."""
    left = original[:, ::2]
    if not np.array_equal(np.sort(left, axis=1), np.tile(np.arange(4), (len(left), 1))):
        raise ValueError("each source camera needs a unique left candidate")
    match = left[:, None, :] == target[:, ::2, None]
    src = match.argmax(-1)
    if (not match.any(-1).all() or (np.sort(src,axis=1) != np.arange(4)).any()
            or not np.array_equal(target[:, 1::2], np.take_along_axis(left, (src+2)%4, axis=1))):
        raise ValueError("inconsistent semantic camera assignment")
    bg = np.take_along_axis(left, (src+1)%4, axis=1)
    return bg.repeat(2, axis=1)


def _stats(pred, y, bg, clusters):
    good = pred == y
    assoc = pred == bg
    left, right = pred[:, ::2], pred[:, 1::2]
    return dict(n=int(y.size), correct=int(good.sum()), unresolved=int((pred < 0).sum()),
                cluster_acc=float(clusters.means(good).mean()), eight=int(good.all(1).sum()),
                background=int(assoc.sum()), cluster_background=float(clusters.means(assoc).mean()),
                opposite_side=int((pred == y.reshape(-1,4,2)[:,:,::-1].reshape(y.shape)).sum()),
                two_sides=int((good[:, ::2] & good[:, 1::2]).sum()),
                same_both_sides=int(((left == right) & (left >= 0)).sum()),
                left=int(good[:, ::2].sum()), right=int(good[:, 1::2].sum()))


def _route_compare(route, baseline, clusters):
    paired = clusters.paired(route.astype(float) - baseline.astype(float))
    paired.update(route_only=int((route & ~baseline).sum()),
                  baseline_only=int((baseline & ~route).sum()),
                  both=int((route & baseline).sum()), neither=int((~route & ~baseline).sum()),
                  delta_pp=100*paired["mean"], ci_pp=[100*a for a in paired["ci"]])
    return paired


def _transitions(p, q, y, z, mask):
    valid = (p >= 0) & (q >= 0) & mask
    both = (p == y) & (q == z) & mask
    return dict(n=int(mask.sum()), original=int(((p == y) & mask).sum()),
                transformed=int(((q == z) & mask).sum()), both=int(both.sum()),
                changed=int(((p != q) & valid).sum()),
                same_semantic=int(((p == q) & valid).sum()),
                both_valid=int(valid.sum()))


def _single_stats(z, bg, clusters):
    # Four option rotations within each camera, already semantically aligned.
    target = bg[:, ::2]

    def report(p):
        good = p == target
        return dict(n=int(target.size), correct=int(good.sum()),
                    unresolved=int((p < 0).sum()), four=int(good.all(1).sum()),
                    cluster_acc=float(clusters.means(good).mean()))

    pred = _decide(z)
    return dict(mean=report(_decide(z.mean(2))),
                rotations=[report(pred[:, :, i]) for i in range(4)],
                stable=int(((pred == pred[:, :, :1]).all(2) & (pred[:, :, 0] >= 0)).sum()),
                all_rotations_correct=int((pred == target[:, :, None]).all(2).sum()))


def _margin(z, gold, bg):
    return (np.take_along_axis(z, gold[..., None], axis=-1)
            - np.take_along_axis(z, bg[..., None], axis=-1))[..., 0]


def _stratified(diff, clusters):
    return dict(**clusters.paired(diff), left=clusters.paired(diff[:, ::2]),
                right=clusters.paired(diff[:, 1::2]))


def summarize(scores, y, cluster, methods, single):
    """Summarize aligned (group, 8, 4) arrays. The last index is semantic.

    Gray/donor indices select displayed slots. Single has shape (group, 4
    cameras, 4 rotations, 4 semantic objects). All comparisons retain ties.
    """
    from mq14_methods import slots

    n = len(cluster)
    clusters = _Clusters(cluster, n)

    def checked(z, shape=(n, 8, 4)):
        a = np.asarray(z, dtype=np.float64)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError("bad score shape or nonfinite logit")
        return a

    s = {k:checked(v) for k,v in scores.items()}
    gold = {k:np.asarray(y[k]) for k in s}
    for key, a in gold.items():
        if a.shape != (n,8) or a.dtype.kind not in "iu" or not np.isin(a, np.arange(4)).all():
            raise ValueError("bad semantic target: "+key)
    if not np.array_equal(gold["roll"], gold["full"]):
        raise ValueError("option rotation changed semantic target")
    bg = {k:_background(gold["full"], gold[k]) for k in VARIANTS}
    arms = {}
    for key, logits in s.items():
        variant = "swap" if key.startswith("swap") else "roll" if key.startswith("roll") else "full"
        if not np.array_equal(gold[key], gold[variant]):
            raise ValueError("mask changed semantic target: "+key)
        arms[key] = _stats(_decide(logits), gold[key], bg[variant], clusters)

    evidence, query, role_stats = {}, {}, {}
    for prefix, variant in (("gray","full"), ("donor","full"), ("roll","roll"), ("swap","swap")):
        indices = np.stack(slots(n, variant), axis=0)
        if (indices.shape != (4,n,8) or indices.dtype.kind not in "iu"
                or (np.sort(indices,axis=0) != np.arange(4)[:,None,None]).any()):
            raise ValueError("each query must assign all four displayed slots")
        target, back = gold[variant], bg[variant]
        masks = np.stack([s[prefix+str(j)] for j in range(4)], axis=2)
        stats, margins = {}, {}
        orig = _margin(s[variant], target, back)
        for label, ix in zip("qedo", indices):
            masked = masks[np.arange(n)[:, None], np.arange(8)[None, :], ix]
            margin = _margin(masked, target, back)
            margins[label] = margin
            stats[label] = _stats(_decide(masked), target, back, clusters)
            stats[label]["margin"] = float(clusters.means(margin).mean())
            stats[label]["margin_loss"] = clusters.paired(orig-margin)
        role_stats[prefix] = stats
        # Positive evidence contrast means masking e lowers M more than masking d.
        evidence[prefix] = _stratified(margins["d"]-margins["e"], clusters)
        query[prefix] = _stratified(margins["q"]-margins["o"], clusters)

    performance, route_vs, predictions = {}, {}, {}
    for variant in VARIANTS:
        pred = {k:_decide(checked(z)) for k,z in methods[variant].items()}
        predictions[variant] = pred
        target = gold[variant]
        performance[variant] = {k:_stats(p,target,bg[variant],clusters) for k,p in pred.items()}
        hits = pred["route"] == target
        route_vs[variant] = {k:_route_compare(hits, p == target, clusters)
                             for k,p in pred.items() if k != "route"}

    full, swapped = gold["full"], gold["swap"]
    changed = full != swapped
    swap, roll = {}, {}
    for name, p in predictions["full"].items():
        if name == "clear":
            continue
        q = predictions["swap"][name]
        swap[name] = {k:_transitions(p,q,full,swapped,m) for k,m in
                      (("change",changed),("stable",~changed))}
        roll[name] = _transitions(p,predictions["roll"][name],full,full,
                                  np.ones_like(changed,dtype=bool))

    return dict(groups=n, cluster_sizes=clusters.sizes.tolist(), seed=SEED, draws=10000,
                evidence=evidence, query=query, roles=role_stats, arms=arms,
                methods=performance, route_vs=route_vs, swap=swap, roll=roll,
                single=_single_stats(checked(single,(n,4,4,4)),bg["full"],clusters))
