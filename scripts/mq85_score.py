"""Score sealed MQ85 training decisions without tuning or selecting prompts.

python -B scripts/mq85_score.py MQ16 MQ58 MQ60 MQ61 MQ83 BLIND RESULTS_JSON SEAL_SHA
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import MODELS, seal
from mq77_policy import require
from mq83_score import targets, BLIND
from mq84_views import PANELS
from mq85_views import PLAN
import mq85_decode
import mq85_policy

AGENTS = tuple("NRABUVMCPLEX")+("direct",)
# Fractional scores represent a fair random choice of a two-view policy.
COMPARISONS = (("M", "NR"), ("M", "C"), ("M", "P"), ("AB", "NR"),
               ("N", "L"), ("R", "L"), ("U", "L"), ("V", "L"), ("A", "L"), ("B", "L"),
               ("NR", "L"), ("AB", "L"), ("NR", "UV"), ("AB", "UV"),
               ("M", "L"), ("C", "L"), ("M", "E"))
SEED = 20261227


def compare(hit, group):
    """Whole group resampling preserves the full denominator and shared fallbacks."""
    names, idx = np.unique(group, return_inverse=True)
    n = len(names)
    require(n >= 2, "group support")
    draws = np.random.default_rng(SEED).integers(n, size=(10000, n))
    denom = np.bincount(idx)[draws].sum(1)
    result = {}
    for x, z in COMPARISONS:
        delta = hit[x]-hit[z]
        sums = np.bincount(idx, weights=delta)
        rates = 100*sums[draws].sum(1)/denom
        result[x+"-"+z] = dict(net=float(delta.sum()), pp=float(100*delta.mean()),
            positive=float(delta[delta > 0].sum()), negative=float(-delta[delta < 0].sum()),
            ci=np.quantile(rates, [.025, .975]).tolist(), group_wins=int(sum(sums > 0)),
            group_losses=int(sum(sums < 0)), omit_group_min=float(delta.sum()-sums.max()))
    return result


def stable(a, b, y, group):
    both = (a == y) & (b == y)
    ties = (a == 0) | (b == 0)
    switch = (a != b) & ~ties
    wrong = (a == b) & ~both & ~ties
    counts = dict(both=int(both.sum()), both_wrong=int(wrong.sum()), flips=int(switch.sum()),
                  tied=int(ties.sum()))
    require(sum(counts.values()) == len(y), "stability partition")
    return dict(counts, groups=len(set(group[switch])), n=len(y))


def score(data, y, meta):
    use = data["rows"]
    hand, alpha = data["h"], data["alpha"]
    require(y.shape == meta["state"].shape and np.isin([y], [-1, 1]).all(), "denominator")
    np.testing.assert_array_equal(use, np.flatnonzero(meta["state"] == 3))
    np.testing.assert_array_equal(hand, meta["hand"][use])
    hit = {}
    for name in AGENTS:
        v = data[name]
        require(v.shape == y.shape and np.isin(v, [-1, 0, 1]).all(), "decisions")
        if name != "direct":
            for mask, fallback in ((abs(meta["state"]) == 1, meta["state"]),
                                   (np.isin(meta["state"], [0, 2]), data["direct"])):
                np.testing.assert_array_equal(v[mask], fallback[mask])
        hit[name] = (v == y).astype(float)
    for pair in ("NR", "AB", "UV"):
        hit[pair] = (hit[pair[0]]+hit[pair[1]])/2
    h = meta["hand"]
    group = meta["group"]

    def summary(mask):
        return dict(n=int(sum(mask)), groups=len(set(group[mask])),
                    hits={k: float(v[mask].sum()) for k, v in hit.items()})

    cells = {k: summary(mask) for k, mask in dict(full=np.ones(len(y), bool), pairs=h != 0,
             rare=h == 1, usual=h == -1, fixed=h == 0).items()}
    move = {}
    for a, b in ("NR", "AB", "UV"):
        move[a+b] = stable(data[a][use], data[b][use], y[use], group[use])
    changed = (data["N"][use]*data["R"][use]) == -1
    followed = data["N"][use]*hand*alpha
    flip_hits = int(hit["M"][use][changed].sum())
    nr = move["NR"]
    nr.update(follow_alpha=int(sum(changed & (followed == 1))),
              follow_beta=int(sum(changed & (followed == -1))), resolved=flip_hits)
    grid = data["grid"]*hand[:, None]
    require(grid.shape == (len(use), 4) and np.isin(grid, (-1, 0, 1)).all(), "single calls")
    all_right = np.all(grid == y[use, None], axis=1)
    all_wrong = np.all(grid == -y[use, None], axis=1)
    joint = dict(correct=int(sum(all_right)), stable_wrong=int(sum(all_wrong)),
                 mixed_or_tied=int(sum(~(all_right | all_wrong))))
    effects = compare(hit, group)
    if nr["tied"] == 0:
        require(effects["M-NR"]["net"] == flip_hits-nr["flips"]/2, "only flips contribute")
    return dict(cells=cells, stability=move, grid=joint, contrasts=effects,
                ties={k: int(sum(data[k] == 0)) for k in AGENTS})


def screening(v):
    nr, ab = (v["stability"][k] for k in ("NR", "AB"))
    d = v["contrasts"]
    support = nr["flips"] >= .05*nr["n"] and nr["groups"] >= 10
    return dict(support=support, old_gain=all(d[k+"-L"]["net"] > 0 for k in "NR"),
                teacher=support and d["M-NR"]["ci"][0] > 0 and d["M-C"]["ci"][0] > 0
                and d["M-P"]["net"] >= 0,
                fixed_text=ab["both"] > nr["both"] and d["AB-NR"]["ci"][0] > 0)


def run(base, mid, last, old, archive, blind, out, pin):
    info = seal(blind, pin)
    require(info["plan"] == PLAN and info["decoder"] == digest(Path(mq85_decode.__file__))
            and info["policy"] == digest(Path(mq85_policy.__file__)), "code changed")
    seal(archive/"blind", BLIND)
    gold = targets(base, mid, last, old, archive/"blind")
    reports = {}
    flags = []
    for panel in PANELS:
        meta = array(archive/f"blind/{panel}.npz")
        reports[panel] = {}
        for key in MODELS:
            data = array(blind/f"{panel}_{key}.npz")
            np.testing.assert_array_equal(data["direct"], array(archive/f"blind/{panel}_{key}.npz")["direct"])
            v = score(data, gold[panel], meta)
            v["screening"] = screening(v)
            reports[panel][key] = v
            flags.append(v["screening"])
            print(panel, key, v["cells"]["full"])
            print(v["stability"], v["grid"])
            print(v["screening"], {k: v["contrasts"][k]["ci"] for k in ("M-C", "M-NR", "AB-NR")})
    gates = {k: all(f[k] for f in flags) for k in flags[0]}
    dump(out, dict(plan=PLAN, predictions=pin, panels=reports, seed=SEED, gates=gates))
    print(gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=7)
    parser.add_argument("pin")
    args = parser.parse_args()
    run(*args.paths, args.pin)
