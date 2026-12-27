"""Component and paired effects for the MQ77 supplied-wrist diagnostic.

Called by mq77_score. Inputs are signed, with zero reserved for unavailable predictions.
"""
import numpy as np

from mq77_policy import first, require


def compare(a, b, group):
    """Resample noun groups as units. Outcomes are correctness flags."""
    diff = np.asarray(a, int) - np.asarray(b, int)
    labels, key = np.unique(group, return_inverse=True)
    size = len(labels)
    require(np.isin(diff, [-1, 0, 1]).all() and size >= 2, "paired contrast")
    sums = np.bincount(key, weights=diff)
    counts = np.bincount(key)
    draws = np.random.default_rng(20261227).integers(size, size=(10000, size))
    rates = 100 * sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    leave = diff.sum() - sums
    return dict(gain=int((diff > 0).sum()), harm=int((diff < 0).sum()),
                net=int(diff.sum()), pp=float(100 * diff.mean()),
                ci=np.quantile(rates, [.025, .975]).tolist(),
                noun_wins=int((sums > 0).sum()), noun_losses=int((sums < 0).sum()),
                leave_one_noun=[int(leave.min()), int(leave.max())])


def cells(action, identity, gold, ref):
    """Positive action = second candidate. Positive identity = anatomical left is second."""
    require(all(np.isin(z, [-1, 1]).all() for z in (gold, ref)), "references")
    matched = (action != 0) & (identity != 0)
    wrong_a = action != -gold * ref
    wrong_h = identity != ref
    good, bad = matched & ~wrong_a & ~wrong_h, matched & wrong_a & wrong_h
    ans = -action * identity
    require(np.array_equal(ans == gold, good | bad), "decomposition")
    counts = dict(both_correct=int(good.sum()), cancelled=int(bad.sum()),
                  only_action=int((matched & wrong_a & ~wrong_h).sum()),
                  only_identity=int((matched & ~wrong_a & wrong_h).sum()),
                  missing=int((~matched).sum()))
    return counts, good, bad


def coupled(first_good, first_bad, second_good, second_bad, k):
    """Exact net both-correct range if at most k shared reference permutations flip."""
    change = second_good.astype(int) - first_good.astype(int)
    jump = second_bad.astype(int) - first_bad.astype(int) - change
    low = np.sort(np.minimum(0, jump))[:k]
    high = np.sort(np.maximum(0, jump))[::-1][:k]
    return dict(net=int(change.sum()), bounds=[int(change.sum()+low.sum()), int(change.sum()+high.sum())])


def supplied(rows, common=False):
    keep = rows["pose"] != 0 if common else np.ones(len(rows["pose"]), bool)
    d = {k: v[keep] for k, v in rows.items()}
    y, h, direct = d["y"], d["identity"], d["direct"]
    use = d["pose"] != 0
    updated = np.where(use, d["pose"], h)
    a, both = d["one"], d["action"]
    t = d["tokens"]
    tokens = {"one": first(t[:, 4:6], d["start"]), "action": t[:, 4:6].sum(axis=1),
              "boxed": t[:, 6:8].sum(axis=1), "wrist": np.zeros(len(y), int)}
    effects = {}
    flags, correct = {}, {}
    paths = (("keep", "one", False), ("color", "action", False),
             ("pose", "one", True), ("joint", "action", True),
             ("box", "boxed", True), ("near", "wrist", True))
    for key, arm, pose in paths:
        action, identity = d[arm], updated if pose else h
        record, good, bad = cells(action, identity, y, d["left"])
        fall = (action == 0) | (identity == 0)
        ans = np.where(fall, direct, -action * identity)
        flags[key] = (good, bad)
        correct[key] = ans == y
        need_id = ~(use & pose)
        requests = dict(one=1, action=2, boxed=2, wrist=0)[arm]
        cost = tokens[arm] + need_id * t[:, 2:4].sum(axis=1) + fall * t[:, :2].sum(axis=1)
        effects[key] = dict(**record, correct=int(correct[key].sum()),
                            fallback_correct=int((fall & correct[key]).sum()),
                            logical=int((requests + 2 * need_id + 2 * fall).sum()),
                            pose_calls=int(len(y) if pose else 0), tokens=int(cost.sum()))
    flip = (a * both == -1) & (h * updated == -1)
    require(np.all(correct["joint"][flip] == correct["keep"][flip]), "double flip")
    differences = {}
    for name, control in (("pose", "keep"), ("color", "keep"), ("joint", "keep"),
                          ("joint", "pose"), ("joint", "color"), ("near", "joint"),
                          ("box", "joint")):
        differences[name + "_minus_" + control] = dict(
            final=compare(correct[name], correct[control], d["noun"]),
            both_correct=coupled(*flags[control], *flags[name], 5))
    return dict(n=len(y), pose_available=int(use.sum()), paths=effects, contrasts=differences,
                direct=int((direct == y).sum()), double_flip=int(flip.sum()),
                removed_cancellation=int((flip & flags["keep"][1] & flags["joint"][0]).sum()),
                created_cancellation=int((flip & flags["keep"][0] & flags["joint"][1]).sum()))
