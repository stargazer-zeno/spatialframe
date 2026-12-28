"""Score the sealed MQ134 crop policies against historical training answers only.

python -B scripts/mq134_score.py MQ16 MQ132 RUN PIN NEW_JSON
Count changes, shared failures, paired outcomes and support for prior losses.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mq8_data import digest
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq101_audit import answers, REPS, SEED
from mq132_score import frozen, pairs
from mq132_stats import events
from mq133_lock import PRIOR
from mq133_stats import bounds, by_prompt
import mq134_lock as lock

same = np.testing.assert_array_equal
CONTRASTS = ("G-M", "C-M", "B-M", "Q-M", "D-M", "Qm-M", "Dm-M", "G-Qm", "G-Dm", "G-B")


def sealed(prior, root, pin):
    meta = seal(root/"blind", pin)
    require(meta["code"] == digest(Path(lock.__file__)) and meta["prior"] == lock.LAST
            and meta["history"] == lock.REF and meta["table"] == lock.TABLE, "predictor version")
    d = lock.selection(root, meta["selected"])
    z = array(root/"blind/votes.npz")
    same(z.pop("ids"), d["ids"])
    require(tuple(z) == lock.ARMS, "arm membership")
    roster, reference = frozen(prior, PRIOR)
    for k in roster:
        same(roster[k], d[k])
    same(z["M"], reference["M"])
    same(z["D"][d["eligible"]], reference["H"][d["eligible"]])
    for k, mask in lock.selection_masks(d).items():
        same(z[k][~mask], z["M"][~mask])
        require(np.isin(z[k], (-1, 1)).all(), "unexpected tie")
    return d, z, reference["L"]


def panel(values, groups, prompts=None, repeated=None):
    result = dict(n=len(groups), groups=len(set(groups)))
    if not len(groups):
        return result
    keys = tuple(values)
    hit = np.stack([values[k] for k in keys], axis=1).astype(int)
    require(hit.shape == (len(groups), len(keys), 2) and np.isin(hit, [0, 1]).all(), "event shape")
    cube, g = by_prompt(hit, prompts, groups) if prompts is not None else (hit, groups)
    result.update(units=len(cube), scores={}, comparisons={})
    for j, k in enumerate(keys):
        v = hit[:, j]
        row = dict(correct=v.sum(0).tolist(), pct=(100*cube[:, j].mean(0)).round(4).tolist(),
                   joint_failure=int((v.sum(1) == 0).sum()), joint_success=int((v.sum(1) == 2).sum()))
        if repeated is not None:
            row.update(repeated=repeated[k].sum(0).tolist(), reversed=(1-v-repeated[k]).sum(0).tolist())
        result["scores"][k] = row
    compare = [(keys.index(k[0]), keys.index(k[1])) for k in (t.split("-") for t in CONTRASTS)]
    changes = np.stack([cube[:, a]-cube[:, b] for a, b in compare], axis=1)
    limits = bounds(changes, g)
    for j, (a, b) in enumerate(compare):
        diff = hit[:, a]-hit[:, b]
        before, after = (hit[:, u].sum(1) == 0 for u in (b, a))
        result["comparisons"][CONTRASTS[j]] = dict(
            gain=(diff > 0).sum(0).tolist(), harm=(diff < 0).sum(0).tolist(), net=diff.sum(0).tolist(),
            pp=(100*changes[:, j].mean(0)).round(4).tolist(), ci95=limits[j] if limits else None,
            new_joint_failure=int((~before & after).sum()), repaired_joint_failure=int((before & ~after).sum()))
    return result


def masks(d):
    active = d["active"]
    cases = dict(all=np.ones(len(active), bool), eligible=d["eligible"], active=active, safe=d["safe"],
                 hand=d["part"] == "hand", geometry_only=active & (d["alt"] == 0))
    for k in ("foot", "leg", "single", "restored", "direct"):
        use = (d["part"] == k) | (d["route"] == k)
        if k in ("foot", "leg"):
            cases[k] = use
        cases["eligible_"+k] = d["eligible"] & use
        cases["active_"+k] = active & use
    for k in ("target", "torso", "code", "base"):
        for name in sorted(set(d[k][active])):
            cases[k+"_"+name] = active & (d[k] == name)
    return cases


def paired(d, votes, edges, equal):
    l, r = edges.T
    for key in ("prompt", "part", "group"):
        same(d[key][l], d[key][r])
    require((d["source"][l] != d["source"][r]).all() and (d["sha"][l] != d["sha"][r]).all(),
            "pair source")
    outcomes = {k: events(z, edges) for k, z in votes.items()}
    scopes = dict(all=np.ones(len(l), bool), eligible=d["eligible"][edges].any(1),
                  active=d["active"][edges].any(1), leg=d["part"][l] == "leg", foot=d["part"][l] == "foot")
    return {key: panel({k: v["both"][ix] for k, v in outcomes.items()}, d["group"][l[ix]],
                       d["prompt"][l[ix]] if equal else None,
                       {k: v["repeated"][ix] for k, v in outcomes.items()}) for key, ix in scopes.items()}


def lost_pairs(d, y, z, baseline, fixed):
    """Attribution only. This selector is never used by an answer policy."""
    old = (baseline[fixed, 0] == y[fixed]).all(1)
    now = (z["M"][fixed, 0] == y[fixed]).all(1)
    lost = fixed[old & ~now & (d["part"][fixed[:, 0]] == "leg")]
    n = lost[z["M"][lost, 0] != y[lost]]
    require(len(lost) == len(n) == 2 and (d["route"][n] == "single").all(), "prior pair losses")
    return dict(pairs=len(lost), eligible=int(d["eligible"][n].sum()), located=int((d["index"][n] > 0).sum()),
                comparable=int(d["active"][n].sum()), safe=int(d["safe"][n].sum()),
                rules_supported=int(d["allowed"][n].sum()),
                recovered={k: int((v[lost, 0] == y[lost]).all(1).sum()) for k, v in z.items()})


def main(source, prior, root, pin, out):
    d, z, baseline = sealed(prior, root, pin)
    y, photos = answers(source, d["ids"])
    require(len(photos) == 609 and photos == set(d["sha"]) and np.isin(y, (-1, 1)).all(), "whitelist")
    fixed, blocks = pairs(d, y, np.ones(len(y), bool))
    edges = np.concatenate(blocks)
    require(len(fixed) == 34 and len(np.unique(fixed)) == 68 and len(blocks) == 27
            and len(edges) == 120, "matching")
    singles = {name: panel({k: v[mask] == y[mask, None] for k, v in z.items()}, d["group"][mask])
               for name, mask in masks(d).items()}
    result = dict(models=["q4", "q8"], reps=REPS, seed=SEED, unanswered=[0, 0], single=singles,
                  fixed=paired(d, z, fixed, False), exhaustive=paired(d, z, edges, True),
                  prior_leg_loss=lost_pairs(d, y, z, baseline, fixed))
    for k, expected in (("single", [473, 480]), ("fixed", [28, 23]), ("exhaustive", [79, 69])):
        same(result[k]["all"]["scores"]["M"]["correct"], expected)
    with out.open("x") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    for k in ("all", "active", "safe"):
        print(k, {a: (t["correct"], t["joint_failure"]) for a, t in singles[k]["scores"].items()})
    print(result["prior_leg_loss"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "prior", "root", "pin", "out"):
        p.add_argument(k, type=str if k == "pin" else Path)
    main(**vars(p.parse_args()))
