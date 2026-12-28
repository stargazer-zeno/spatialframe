"""Score previously sealed MQ135 strategies on the MQ16 training whitelist.

python -B scripts/mq135_score.py MQ16 MQ132 MQ134 RUN PIN NEW_JSON
Reports primary matched controls, unrestricted height and same-image repairs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mq8_data import digest
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq101_audit import answers, SEED, REPS
from mq132_score import pairs
from mq132_stats import events
from mq133_stats import bounds, by_prompt
import mq135_lock as lock
from mq135_select import scopes

same = np.testing.assert_array_equal
CONTRASTS = ("QG-M", "AG-M", "QH-M", "AH-M", "QF-M", "AF-M",
             "QG-AG", "QH-AH", "QG-QH", "AG-AH", "QG-QF", "AG-AF", "QF-AF")


def sealed(prior, last, root, pin):
    meta = seal(root/"blind", pin)
    require(meta["code"] == digest(Path(lock.__file__)) and meta["last"] == lock.LAST, "lock version")
    d, pred, z = lock.inputs(prior, last, root, meta["selected"])
    v = array(root/"blind/votes.npz")
    same(v.pop("ids"), d["ids"])
    require(tuple(v) == lock.ARMS, "method order")
    same(v["M"], pred["M"])
    same(v["QG"], pred["G"])
    for k in lock.sel.ARMS:
        same(v[k], np.where(z[k][:, None], z[k][:, None], pred["M"]))
        require(np.isin(v[k], [-1, 1]).all(), "missing answer")
    return d, z, v


def metrics(hit, groups, prompt=None, repeats=None):
    total = len(groups)
    out = dict(n=total, groups=len(set(groups)))
    if not total:
        return out
    keys = tuple(hit)
    cube = np.stack(list(hit.values()), axis=1).astype(int)
    require(cube.shape == (total, len(keys), 2) and np.isin(cube, (0, 1)).all(), "binary panel")
    values, g = by_prompt(cube, prompt, groups) if prompt is not None else (cube, groups)
    out.update(units=len(values), scores={}, comparisons={})
    for j, k in enumerate(keys):
        row = dict(correct=cube[:, j].sum(0).tolist(), pct=(100*values[:, j].mean(0)).round(4).tolist(),
                   joint_failure=int((cube[:, j].sum(1) == 0).sum()))
        if repeats is not None:
            row.update(repeated=repeats[k].sum(0).tolist(), reversed=(1-cube[:, j]-repeats[k]).sum(0).tolist())
        out["scores"][k] = row
    contrasts = [tuple(keys.index(k) for k in t.split("-")) for t in CONTRASTS]
    changes = np.stack([values[:, a]-values[:, b] for a, b in contrasts], axis=1)
    limits = bounds(changes, g)
    for j, (a, b) in enumerate(contrasts):
        delta = cube[:, a]-cube[:, b]
        missed = [cube[:, u].sum(1) == 0 for u in (a, b)]
        out["comparisons"][CONTRASTS[j]] = dict(gain=(delta > 0).sum(0).tolist(),
            harm=(delta < 0).sum(0).tolist(), net=delta.sum(0).tolist(),
            pp=(100*changes[:, j].mean(0)).round(4).tolist(), ci95=limits[j] if limits else None,
            new_joint_failure=int((missed[0] & ~missed[1]).sum()),
            repaired_joint_failure=int((~missed[0] & missed[1]).sum()))
    return out


def panels(d, z, hit):
    main = scopes(d, z)
    gain = hit["QG"] & ~hit["M"]
    same(gain[:, 0], gain[:, 1])
    require(gain[:, 0].sum() == 3 and not (hit["M"] & ~hit["QG"]).any(), "previous repairs")
    main.update(all=d["ids"] >= 0, repairs=gain[:, 0],
                added_depth=(z["QF"] != 0) & (d["code"] == "depth"))
    for k in ("hand", "foot", "leg"):
        main[k] = d["part"] == k
    for k in ("single", "direct", "restored"):
        main[k] = d["eligible"] & (d["route"] == k)
    for k in sorted(set(d["code"][d["eligible"]])):
        main["rule_"+k] = d["eligible"] & (d["code"] == k)
    return {k: metrics({m: v[use] for m, v in hit.items()}, d["group"][use])
            for k, use in main.items()}


def paired(d, z, pred, edges, equal):
    a, b = edges.T
    for key in ("prompt", "group", "part"):
        same(d[key][a], d[key][b])
    require((d["source"][a] != d["source"][b]).all() and (d["sha"][a] != d["sha"][b]).all(),
            "paired source")
    parts = scopes(d, z)
    choices = {k: parts[k][edges].any(1) for k in ("eligible", "different", "q_support", "q_disagree", "q_higher")}
    choices.update(all=a >= 0, leg=d["part"][a] == "leg", foot=d["part"][a] == "foot")
    values = {k: events(v, edges) for k, v in pred.items()}
    return {k: metrics({m: v["both"][take] for m, v in values.items()}, d["group"][a[take]],
                       d["prompt"][a[take]] if equal else None,
                       {m: v["repeated"][take] for m, v in values.items()}) for k, take in choices.items()}


def main(source, prior, last, root, pin, out):
    d, z, pred = sealed(prior, last, root, pin)
    y, photos = answers(source, d["ids"])
    require(set(d["sha"]) == photos and len(photos) == 609 and np.isin(y, [-1, 1]).all(), "train cohort")
    hit = {k: a == y[:, None] for k, a in pred.items()}
    fixed, blocks = pairs(d, y, np.ones(len(y), bool))
    full = np.concatenate(blocks)
    require(len(fixed) == 34 and len(np.unique(fixed)) == 68 and len(blocks) == 27 and len(full) == 120,
            "pairing")
    result = dict(models=["q4", "q8"], seed=SEED, reps=REPS, unanswered=[0, 0],
                  single=panels(d, z, hit), fixed=paired(d, z, pred, fixed, False),
                  exhaustive=paired(d, z, pred, full, True))
    for k, expected in (("single", [476,483]), ("fixed", [29,24]), ("exhaustive", [80,70])):
        same(result[k]["all"]["scores"]["QG"]["correct"], expected)
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    for k in ("all", "repairs", "q_support", "q_higher"):
        print(k, {a: v["correct"] for a, v in result["single"][k].get("scores", {}).items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "prior", "last", "root", "pin", "out"):
        cli.add_argument(k, type=str if k == "pin" else Path)
    main(**vars(cli.parse_args()))
