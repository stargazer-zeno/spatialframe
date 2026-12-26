"""Post-hoc matched-pair audit for MQ49, keeping original prompt weights.

python -B scripts/mq49_audit.py BASE SEALED SCORES NEW_JSON
Input is the complete MQ49 archive and its aggregate output. No refit.
"""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from mq8_data import dump
from mq16_fit import require, load
from mq25_score import sign
from mq30_data import plan, labels, LOWER
from mq49_score import MODELS, PINS, SCENES, validate


def decompose(edges, a, b, h, y):
    """Contribution in points is additive, unlike rates within each stratum."""
    parts = ("same", "opposite", "missing")
    by_prompt = defaultdict(list)
    counts = dict.fromkeys(parts, 0)
    for i, j, q in edges:
        k = "missing" if not h[i] or not h[j] else "same" if h[i] == h[j] else "opposite"
        def both(v):
            return sum(v[i, t] == y[i] and v[j, t] == y[j] for t in range(4))/4
        by_prompt[q].append((k, both(b)-both(a)))
        counts[k] += 1
    if not by_prompt:
        return dict(n=0)
    values = np.array([[sum(d for k, d in entries if k == part)/len(entries)
                        for part in parts] for entries in by_prompt.values()])*100
    net = values.sum(1)
    removed = (net.sum()-net)/(len(net)-1) if len(net) > 1 else None
    return dict(n=len(edges), counts=counts, prompts=len(net), pp=float(net.mean()),
                contributions=dict(zip(parts, values.mean(0).tolist())),
                leave_one_out=None if removed is None else [float(removed.min()), float(removed.max())],
                better=int((net > 1e-10).sum()), worse=int((net < -1e-10).sum()))


def audit(public, idx, ids, y, data, ref):
    a, b, h = (data[k] for k in ("M", "P", "h"))
    for z, g in enumerate(data["grid"]):
        for j in range(4):
            require(a[z, j] == sign(g[j, j]) and b[z, j] == sign((g[j, j]+g[j, j ^ 1])/2),
                    "scalar replay")
    unstable = (a != a[:, :1]).any(1)
    right = (b == y[:, None]).all(1)
    wrong = (b != y[:, None]).all(1) & (b == b[:, :1]).all(1)
    result = dict(from_unstable=int(unstable.sum()), to_right=int((unstable & right).sum()),
                  to_wrong=int((unstable & wrong).sum()))
    groups = defaultdict(list)
    for pos, i in enumerate(ids):
        r = public[i]
        groups[idx[i]["part"], r["question"], tuple(r["options"])].append(pos)
    edges = dict(change=[], keep=[])
    for q, positions in groups.items():
        for i, j in combinations(positions, 2):
            x, z = ids[i], ids[j]
            if idx[x]["group"] != idx[z]["group"] and public[x]["sha"] != public[z]["sha"]:
                edges["keep" if y[i] == y[j] else "change"].append((i, j, q))
    for k, rows in edges.items():
        r = decompose(rows, a, b, h, y)
        prev = ref["pairs"][k]
        require(r["n"] == prev["n"], "edge count")
        if rows:
            require(r["prompts"] == prev["prompts"] and
                    np.isclose(r["pp"], prev["P_minus"]["M"][0], rtol=0, atol=1e-10) and
                    all(v == prev["order"][t]["n"] for t, v in r["counts"].items()), "pair replay")
        result[k] = r
    return result


def run(base, folder, scores, out):
    validate(folder)
    public, idx, _, parts = plan(base)
    results = {}
    for kind in PINS:
        summary = load(scores/(kind+".json"))
        truth = labels(idx, LOWER if kind == "lower" else ("hand",))
        for name in SCENES[kind]:
            for model in MODELS:
                with np.load(folder/(name+"_"+model+".npz"), allow_pickle=False) as f:
                    ids = f["index"]
                    data = {k: f[k] for k in ("M", "P", "h", "grid")}
                for part in ((*LOWER, kind) if kind == "lower" else (kind,)):
                    select = parts[ids] == part if part != "lower" else np.isin(parts[ids], LOWER)
                    key = name+"_"+part
                    ref = summary[key]["models"][model]
                    selected = {k: v[select] for k, v in data.items()}
                    results.setdefault(key, {})[model] = audit(
                        public, idx, ids[select], truth[ids[select]], selected, ref)
    dump(out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "folder", "scores", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
