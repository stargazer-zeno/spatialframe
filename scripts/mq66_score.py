"""Score sealed MQ66 predictions on the pinned lower-limb training questions.

python -B scripts/mq66_score.py BASE ROOT
Reports costs, gains and harms, paired intervals and grouped same-question pairs.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import plan, labels, LOWER
from mq46_pairs import pairs, aggregate
from mq61_score import array, effects
import mq66_predict
from mq66_predict import KEYS, ARMS, masks, PINS, PROTOCOL

COMPARE = dict(all=("P", "FQSVBILRZG"), recover=("Q", "FG"), single=("S", "F"),
               only_S=("S", "F"), only_Q=("Q", "F"), both=("Q", "S"))
SHORT = ("F", "Q", "S", "P", "V", "B", "D", "G")


def cost(arm, m):
    n = int(sum(m["all"]))
    if arm in ("S", "V", "left", "right", "anti", "coin"):
        n -= int(sum(m["single"]))
    elif arm == "G":
        n -= int(sum(m["union"]))
    elif arm in ("P", "I", "L", "R", "Z"):
        n -= int(sum(m["only_S"]))
    return 2*n


def pairs_summary(links, p, y, active):
    out = {}
    for group in ("keep", "change"):
        a, b, tag = links[group].T
        for scope, mask in (("all", np.ones(len(tag), bool)), ("affected", active[a] | active[b])):
            ids = tag[mask]
            rec = dict(n=len(ids), prompts=len(set(ids)))
            if len(ids):
                for k in SHORT:
                    ok = p[k] == y
                    both = ok[a[mask]] & ok[b[mask]]
                    rec[k] = [int(sum(both)), float(aggregate(both, ids).mean())]
            out[group+"_"+scope] = rec
    return out


def evaluate(p, m, y, groups, links):
    rows = {}
    for label, mask in m.items():
        rows[label] = dict(n=int(mask.sum()), **{k: int(sum(mask & (x == y))) for k, x in p.items()})
    gaps = {}
    for label, (first, others) in COMPARE.items():
        table = {"vs_"+k: p[k] for k in others}
        table["G"] = p[first]
        gaps[label] = effects(table, y, groups, m[label])
    overlap = m["both"] & (p["Q"] != p["S"])
    return dict(counts=rows, gaps=gaps, conflict=dict(n=int(sum(overlap)),
                **{k: int(sum(overlap & (p[k] == y))) for k in SHORT}),
                both_wrong_F={k: int(sum((p[k] != y) & (p["F"] != y))) for k in SHORT},
                missing={k: int(sum(x == 0)) for k, x in p.items()},
                links=pairs_summary(links, p, y, m["union"]))


def gate(result):
    c, g = result["counts"], result["gaps"]
    return dict(pair=g["recover"]["vs_F"]["ci"][0] > 0 and c["recover"]["Q"] > c["recover"]["G"],
                single=g["single"]["vs_F"]["ci"][0] > 0 and
                all(c["single"]["S"] > c["single"][k] for k in ("left", "right", "coin")),
                union=g["all"]["vs_F"]["ci"][0] > 0 and
                all(c["all"]["P"] >= c["all"][k] for k in "QSVBILRZG") and
                all(c[part]["P"] >= c[part]["F"] for part in LOWER))


def run(base, root):
    folder = root/"predictions"
    s = load(folder/"seal.json")
    require(s["code"] == digest(Path(mq66_predict.__file__)) and s["protocol"] == digest(PROTOCOL)
            and s["inputs"] == PINS, "prediction version")
    verify(folder, s["files"])
    pred = {k: array(folder/(k+".npz")) for k in KEYS}
    for p in pred.values():
        require(set(p) == set(ARMS) and all(x.shape == (369,) and np.isin(x, (-1, 0, 1)).all()
                for x in p.values()), "incomplete")
    c = array(folder/"masks.npz")
    m = masks(c)
    public, idx, _, parts = plan(base)
    ids = c["ids"]
    np.testing.assert_array_equal(ids, np.flatnonzero(np.isin(parts, LOWER)))
    y = labels(idx, LOWER)[ids]
    links = pairs(*[[v[i] for i in ids] for v in (public, idx)], y)
    models = {k: evaluate(p, m, y, c["group"], links) for k, p in pred.items()}
    checks = {k: gate(r) for k, r in models.items()}
    wrong = {label: {k: int(sum(mask & (pred["q4"][k] != y) & (pred["q8"][k] != y))) for k in SHORT}
             for label, mask in m.items()}
    out = root/"score"
    out.mkdir()
    for k, rec in models.items():
        print(k, rec["counts"]["all"], checks[k])
        print(k, rec["gaps"]["all"]["vs_F"], rec["conflict"])
    dump(out/"results.json", dict(models=models, checks=checks, inputs={k: cost(k, m) for k in ARMS},
        advance=all(all(s.values()) for s in checks.values()), common_failures=wrong))
    dump(out/"seal.json", dict(code=digest(Path(__file__)), predictions=digest(folder/"seal.json"),
                               results=digest(out/"results.json")))
    print(out/"results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("root", type=Path)
    run(**vars(cli.parse_args()))
