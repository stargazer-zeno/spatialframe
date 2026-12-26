"""Score sealed MQ68 predictions on exposed training rows, with paired intervals.

python -B scripts/mq68_score.py BASE ROOT
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import plan, labels, LOWER
from mq46_pairs import pairs, aggregate
from mq61_score import array
import mq68_predict
from mq68_predict import COST, PART, PIN, PROTOCOL


def transitions(x, z, y):
    return dict(gained=int(sum((x == y) & (z != y))), hurt=int(sum((x != y) & (z == y))),
                changed=int(sum(x != z)))


def effects(p, y, group):
    code = np.unique(group, return_inverse=True)[1].ravel()
    n = int(code.max()+1)
    w = np.random.default_rng(20261226).multinomial(n, np.full(n, 1/n), size=10000)
    sizes = w @ np.bincount(code)
    out = {}
    for k in "AQTVIBD":
        diff = (p["U"] == y).astype(int)-(p[k] == y)
        draws = (w @ np.bincount(code, weights=diff))/sizes
        out[k] = dict(**transitions(p["U"], p[k], y), pp=float(100*diff.mean()),
                      ci=(100*np.quantile(draws, [.025, .975])).tolist())
    return out


def overlap(p, y):
    q, t, u = (p[k] for k in "QTU")
    diff = q != t
    return dict(both=int(sum((q == y) & (t == y))), neither=int(sum((q != y) & (t != y))),
                only_Q=int(sum((q == y) & (t != y))), only_T=int(sum((q != y) & (t == y))),
                split=int(sum(diff)), abstain=int(sum(u[diff] == 0)),
                vs_Q=transitions(u[diff], q[diff], y[diff]),
                vs_T=transitions(u[diff], t[diff], y[diff]))


def paired(p, y, links):
    result = {}
    for label in ("change", "keep"):
        a, b, t = links[label].T
        rec = dict(n=len(t), prompts=len(set(t)))
        for k, x in p.items():
            hit = (x[a] == y[a]) & (x[b] == y[b])
            rec[k] = dict(both=int(hit.sum()), macro=float(aggregate(hit, t).mean()) if len(t) else None)
        result[label] = rec
    return result


def gate(c, gaps, links):
    row = c["active"]
    return dict(interval=all(gaps[k]["ci"][0] > 0 for k in "AQ"),
                controls=all(row["U"] > row[k] for k in "VTZI") and
                all(row["U"] >= row[k] for k in "BD"),
                parts=all(c[x]["U"] >= max(c[x]["A"], c[x]["Q"]) for x in ("hand", "lower")),
                paired=all(v["n"] > 0 and v["U"]["macro"] >= v["A"]["macro"] for v in links.values()))


def evaluate(d, public, idx, truth):
    ids, m, part = d["ids"], d["use"], d["part"]
    all_y = truth[ids]
    y = all_y[m]
    require(np.isin(all_y, (-1, 1)).all() and len(y) == 399, "answers")
    p = {k: d[k][m] for k in COST}
    require(all(np.array_equal(d[k][~m], d["A"][~m]) and np.isin(d[k], (-1, 0, 1)).all()
                for k in p), "coverage drift")
    c = dict(all=dict(n=len(ids), **{k: int(sum(d[k] == all_y)) for k in p}))
    masks = dict(active=np.ones_like(y, bool), lower=part != "hand")
    for label, ix in (masks | {v: part == v for v in PART}).items():
        c[label] = dict(n=int(sum(ix)), **{k: int(sum(ix & (x == y))) for k, x in p.items()})
    links = pairs(*[[item[i] for i in ids[m]] for item in (public, idx)], y)
    edges = paired(p, y, links)
    gaps = effects(p, y, d["linked"])
    return dict(counts=c, missing={k: int(sum(d[k] == 0)) for k in p}, groups=len(set(d["linked"])),
                pairs=edges, gaps=gaps, checks=gate(c, gaps, edges), overlap=overlap(p, y))


def run(base, root):
    folder = root/"predictions"
    s = load(folder/"seal.json")
    require(s["protocol"] == digest(PROTOCOL) and s["previous"] == PIN and
            s["code"] == digest(Path(mq68_predict.__file__)), "prediction version")
    verify(folder, s["files"])
    public, idx, _, _ = plan(base)
    truth = labels(idx, ("hand",))+labels(idx, LOWER)
    data = {}
    for k in ("q4", "q8"):
        data[k] = z = evaluate(array(folder/(k+".npz")), public, idx, truth)
        print(k, z["counts"]["active"], z["checks"])
        print(z["gaps"]["A"], z["gaps"]["Q"], z["overlap"])
    result = dict(models=data, inputs={k: 420+399*v for k, v in COST.items()},
                  advance=all(all(v["checks"].values()) for v in data.values()))
    out = root/"score"
    out.mkdir()
    dump(out/"results.json", result)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), results=digest(out/"results.json"),
                               predictions=digest(folder/"seal.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("root", type=Path)
    run(**vars(cli.parse_args()))
