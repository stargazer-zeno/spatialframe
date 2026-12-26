"""Score sealed MQ24 predictions in paired units. Train metadata only.

Usage: python -B scripts/mq24_score.py INPUT FIT NEW.json.
Produces aggregate counts, cluster intervals, controls and the decision.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, checked
from mq23_transfer import verify
from mq24_data import load, SEED
from mq24_fit import CASES, code, splits

BASES = ("center", "rect_center", "mean_hand", "W")
DRAWS = 10000


def groups(rows):
    """All names touching the same photo share a resampling component."""
    parent = {r["name"]: r["name"] for r in rows}
    first = {}

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k

    for r in rows:
        k = r["name"]
        prev = first.setdefault(r["photo"], k)
        parent[root(k)] = root(prev)
    return {k: root(k) for k in parent}


def per_name(rows):
    idx = defaultdict(list)
    for i, r in enumerate(rows):
        idx[r["name"]].append(i)
    return {k: np.asarray(idx[k]) for k in sorted(idx)}


def estimates(diff, components, alpha):
    """Retain noun weighting when sampling clusters of unequal sizes."""
    unique, pos = np.unique(components, return_inverse=True)
    n = len(unique)
    mass = np.bincount(pos)
    sums = np.bincount(pos, weights=diff)
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    rates = sums[draws].sum(1)/mass[draws].sum(1)
    return dict(groups=n, largest=int(mass.max()),
                ci=np.quantile(rates*100, [alpha/2, 1-alpha/2]).tolist())


def compare(rows, pred, base, clusters, alpha=.05):
    y = np.array([r["target"] for r in rows])
    h, c = (np.array([p[k] for p in pred]) == y for k in ("WAF", base))
    vals = h.astype(float)-c
    index = per_name(rows)
    d = np.array([vals[i].mean() for i in index.values()])
    return dict(n=len(y), fixed=int((h & ~c).sum()), broken=int((c & ~h).sum()),
                micro_pp=float(100*vals.mean()), macro_pp=float(100*d.mean()),
                wins=int((d > 0).sum()), losses=int((d < 0).sum()), level=1-alpha,
                noun=estimates(d, list(index), alpha),
                component=estimates(d, [clusters[k] for k in index], alpha))


def metrics(rows, pred, keys):
    y = np.array([r["target"] for r in rows])
    idx = per_name(rows)
    result = {}
    for key in keys if rows else []:
        p = np.array([r[key] for r in pred])
        assert np.isin(p, [-1, 0, 1]).all()
        hit = p == y
        result[key] = dict(hits=int(hit.sum()), ties=int((p == -1).sum()),
                           macro=float(np.mean([hit[j].mean() for j in idx.values()])))
    return dict(n=len(rows), names=len(idx), images=len({r["photo"] for r in rows}),
                target1=int(y.sum()), methods=result)


def subset(rows, pred, flag):
    use = [i for i, (r, p) in enumerate(zip(rows, pred)) if flag(r, p)]
    return [rows[i] for i in use], [pred[i] for i in use]


def pairs(rows, pred):
    dual = defaultdict(list)
    for r, p in zip(rows, pred):
        if r["flags"]["dual"]:
            dual[r["person"]].append((r, p))
    assert all(len(g) == 2 and {r["target"] for r, _ in g} == {0, 1} for g in dual.values())
    return dict(n=len(dual), both={key: sum(all(p[key] == r["target"] for r, p in g)
                                           for g in dual.values())
                                   for key in ("center", "rect_center", "W", "WA", "WF", "WAF")})


def read_case(data, fit, case):
    version, how = CASES[case]
    rows = load(data, version)
    pred = checked(fit, case+".jsonl", "seal.json")
    assert [p["index"] for p in pred] == list(range(len(rows)))
    params = json.loads((fit/(case+".models.json")).read_bytes())
    folds = list(splits(rows, how))
    assert len(params) == len(folds)
    for (key, train, test), entry in zip(folds, params):
        assert entry["held"] == key and len(train) == entry["n_train"] and len(test) == entry["n_test"]
        assert not {rows[i]["photo"] for i in train} & {rows[i]["photo"] for i in test}
        if how == "noun":
            assert not {rows[i]["name"] for i in train} & {rows[i]["name"] for i in test}
    taken = set()
    for i, item in enumerate(pred):
        j = item["swap"]
        assert ("wrong" in item["pred"]) == (j is not None)
        if j is not None:
            assert j not in taken and rows[i]["photo"] != rows[j]["photo"]
            assert rows[i]["name"] == rows[j]["name"]
            taken.add(j)
    assert taken == {p["index"] for p in pred if p["swap"] is not None}
    return rows, [p["pred"] for p in pred], params


def report(rows, pred, params, full):
    keys = sorted(set(pred[0])-{"wrong"})
    clusters = groups(rows)
    stats = metrics(rows, pred, keys)
    folds = dict(count=len(params), purged=sum(r["purged"] for r in params),
                 max_gradient=max(m["residual"] for r in params for m in r["models"].values()))
    contrasts = {k: compare(rows, pred, k, clusters) for k in BASES}
    result = dict(total=stats, versus=contrasts, folds=folds, dual=pairs(rows, pred))
    if not full:
        return result
    strata = {}
    for key in ("arm", "fingers", "both", "familiar"):
        strata[key] = metrics(*subset(rows, pred, lambda r, p: r["flags"][key]), keys)
    for key in range(4):
        strata[str(key)] = metrics(*subset(rows, pred, lambda r, p: 2*r["side"]+r["target"] == key), keys)
    result["strata"] = strata
    a, b = subset(rows, pred, lambda r, p: "wrong" in p)
    result["substitution"] = dict(total=metrics(a, b, ("WAF", "wrong")),
                                   versus=compare(a, b, "wrong", clusters))
    a, b = subset(rows, pred, lambda r, p: r["flags"]["both"])
    effects = {}
    if a:
        for k in ("WA", "WF", "swap_arm", "swap_dense"):
            effects[k] = compare(a, b, k, clusters, .025)
    result["conditional"] = effects
    result["incidence"] = [len(v) for v in per_name(rows).values()]
    return result


def gate(main, offset):
    keys = {}
    for k in BASES:
        effect = main["versus"][k]
        other = offset["versus"][k]
        keys[k] = bool(effect["macro_pp"] >= 3 and effect["noun"]["ci"][0] > 0
                       and effect["micro_pp"] > 0 and other["micro_pp"] > 0
                       and other["macro_pp"] > 0)
    keys["substitution"] = main["substitution"]["versus"]["macro_pp"] >= 3
    ok = main["strata"]["both"]
    independent = {}
    for part, remove in (("arm", "WF"), ("fingers", "WA")):
        independent[part] = bool(ok["n"] >= 100 and ok["names"] >= 10 and
                                 main["conditional"][remove]["noun"]["ci"][0] > 0)
    return dict(passed=all(keys.values()), criteria=keys, conditional=independent)


def validate(data, fit):
    if not __debug__:
        raise RuntimeError("use assertions")
    seal = json.loads((fit/"seal.json").read_bytes())
    if seal["inputs"] != digest(data/"seal.json") or seal["code"] != code():
        raise ValueError("incompatible inputs")
    verify(fit, seal["files"])


def run(data, fit, output):
    validate(data, fit)
    results = {k: report(*read_case(data, fit, k), k == "main") for k in CASES}
    for name, count in (("main", 2330), ("photo", 2330), ("offset", 2334)):
        if results[name]["total"]["methods"]["center"]["hits"] != count:
            raise ValueError("MQ23 control changed")
    outcome = gate(results["main"], results["offset"])
    dump(output, dict(**results, gate=outcome, draws=DRAWS, seed=SEED, code=digest(Path(__file__)),
                      coverage=digest(data/"coverage.json"), fit=code()))
    print(outcome)
    print({k: [v["hits"], round(v["macro"], 5)] for k, v in results["main"]["total"]["methods"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "fit", "output"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
