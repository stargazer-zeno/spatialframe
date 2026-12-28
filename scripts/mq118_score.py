"""Score sealed MQ118 answers against the existing HICO training-side proxy.

python -B scripts/mq118_score.py MQ90 RUN BLIND_SHA NEW_JSON
Emits group summaries, paired intervals and exact random review distributions.
"""
import argparse
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_auto import LABELS
from mq90_score import LOCKED, paired, SEED
from mq114_score import draw
import mq118_decode as decoder
from mq118_select import PLAN, PANELS, QUOTA

MAIN = (("C", "S"), ("F", "S"), ("C", "F"), ("S", "D"))
WEAK = (("W", "C"), ("W", "S"), ("WF", "S"), ("WF", "F"))
FIELDS = MODELS+("fewer_joint", "both_correct")


def frozen(run, pin):
    meta = seal(run/"blind", pin)
    require(meta["code"] == digest(Path(decoder.__file__)) and meta["plan"] == digest(PLAN), "lock")
    seal(run/"selected", meta["selected"])
    return array(run/"blind/votes.npz"), load(run/"selected/rows.json")


def truth(root, d, rows):
    seal(root/"locked", LOCKED)
    refs, poses = (load(root/"locked"/f"{key}.json") for key in ("decisions", "evidence"))
    labels = load(root/"corrected/labels.json", LABELS)
    for i, (r, v, p) in enumerate(zip(rows, refs, poses, strict=True)):
        require(r["sha"] == d["sha"][i] and r["name"] == d["name"][i]
                and all(r[k] == v[k] for k in ("panel", "i", "state", "name", "sha", "h"))
                and all(r[k] == p[k] for k in ("sha", "size", "person", "name")), "target alignment")
        for j, model in enumerate(MODELS):
            require(v[model]["L"] == d["S"][i, j] and v[model]["D"] == d["D"][i, j], "baseline")
    y = np.array([r["y"] for r in labels])
    require(len(y) == len(refs) == 422 and np.isin(y, (-1, 1)).all(), "proxy answers")
    return y


def indicators(pred, y):
    hit = pred == y[:, None]
    return np.column_stack((hit, hit.any(1), hit.all(1))).astype(int)


def statistics(pred, y):
    successes = indicators(pred, y).sum(0)
    return dict(correct=successes[:2].tolist(), unanswered=(pred == 0).sum(0).tolist(),
                failed_together=len(y)-int(successes[2]), correct_together=int(successes[3]))


def assignment(delta, groups, selected):
    """Count all equal-quota lists, retaining unaltered rows in the sample space."""
    ways = Counter({0: 1})
    total = 1
    for group, k in groups:
        require(sum(selected[group]) == k, "review quota")
        term = draw(delta[group], k)
        result = Counter()
        for x, n in ways.items():
            for z, m in term.items():
                result[x+z] += n*m
        ways = result
        total *= comb(len(group), k)
    actual = int(sum(delta[selected]))
    require(sum(ways.values()) == total and ways[actual] > 0, "allocation support")
    mean = sum(v*n for v, n in ways.items())/total
    return dict(actual=actual, mean=round(mean, 6), above_mean=round(actual-mean, 6),
                tail_ge=round(sum(n for v, n in ways.items() if v >= actual)/total, 8),
                assignments=str(total), counts={str(v): str(n) for v, n in sorted(ways.items())})


def panel(d, y, mask, weak):
    arms = decoder.BASE+(decoder.WEAK if weak else ())
    pairs = MAIN+(WEAK if weak else ())
    groups = [(np.flatnonzero((d["panel"] == p) & d["single"]), QUOTA[p])
              for p in PANELS if np.any((d["panel"] == p) & mask)]
    require(all(mask[ix].all() for ix, _ in groups), "incomplete panel")
    scores = {a: indicators(d[a], y) for a in arms}
    pick = mask & d["selected"]
    random = {}
    for name, new, old in (("C-S", "F", "S"), ("W-S", "WF", "S"), ("W-C", "WF", "F")):
        if new not in scores:
            continue
        delta = scores[new]-scores[old]
        random[name] = {k: assignment(delta[:, j], groups, pick) for j, k in enumerate(FIELDS)}
    out = dict(random=random)
    for scope, use in (("all", mask), ("single", mask & d["single"]), ("selected", pick)):
        names = d["name"][use]
        result = {a: statistics(d[a][use], y[use]) for a in arms}
        comp = {}
        for a, b in pairs:
            label = a+"-"+b
            if scope == "all":
                comp[label] = {k: paired(scores[a][use, j], scores[b][use, j],
                                         np.ones(len(names), int), names) for j, k in enumerate(FIELDS)}
                if label in random:
                    require(all(comp[label][k]["net"] == random[label][k]["actual"] for k in FIELDS),
                            "list effect")
            else:
                delta = (scores[a]-scores[b])[use]
                comp[label] = dict(gain=(delta > 0).sum(0).tolist(), harm=(delta < 0).sum(0).tolist())
        out[scope] = dict(n=int(sum(use)), nouns=len(set(names)), scores=result, paired=comp)
    return out


def main(root, run, pin, out):
    require(not out.exists(), "existing output")
    d, rows = frozen(run, pin)
    y = truth(root, d, rows)
    panels = {k: panel(d, y, mask, k not in ("all", "crossed")) for k, mask in decoder.scopes(d).items()}
    dump(out, dict(plan=digest(PLAN), code=digest(Path(__file__)), blind=pin, reference=LABELS,
                   seed=SEED, draws=10000, split="exposed_hico_train", evidence_verified=False,
                   field_order=FIELDS, panels=panels))
    print("HICO train", len(y), "Qwen 4B / 8B", out.resolve(), digest(out))
    for name, p in panels.items():
        print(name, {a: (s["correct"], s["failed_together"], s["correct_together"])
                     for a, s in p["all"]["scores"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("pin")
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
