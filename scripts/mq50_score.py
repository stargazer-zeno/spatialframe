"""Grouped evaluation of sealed MQ50 predictions. No tuning.

python -B scripts/mq50_score.py MQ24_INPUT MQ16 MQ8 MQ37_RUN FIT NEW
Only aggregated external.json and mirror.json are suitable for publication.
"""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import numpy as np

from mq16_fit import require, load
from mq23_transfer import verify
from mq24_score import groups, per_name, estimates
from mq30_data import components
from mq38_run import questions, scope
from mq46_pairs import compare, aggregate, pairs
from mq50_fit import code, PINS, DATA, external, plan, labels, LOWER, MODELS
from mq50_loss import counts, relation_links, ARMS

GEOM = ("point", "degree", "WAF", "mean_hand")
COMPARE = ("point", "degree", "BBh")


def validate(folder):
    seal = load(folder/"seal.json")
    names = ["main", "offset"]+[c+"_"+m for c in ("joint", "hand") for m in MODELS]
    require(seal["external"] == DATA and seal["mirror"] == PINS and seal["code"] == code()
            and seal["verified_identity"] is False and
            set(seal["files"]) == {name+s for name in names for s in (".json", ".npz")}, "fit")
    verify(folder, seal["files"])


def values(path, keys, n):
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == set(keys), "methods")
        result = dict(f)
    require(all(a.shape == (n,) and (k == "ids" or np.isin(a, [-1, 0, 1]).all())
                for k, a in result.items()), "outputs")
    return result


def summary(rows, held, states, pred):
    names = per_name(rows)
    photo, text, side, slot = [np.asarray([r[k] for r in rows])
                                for k in ("photo", "name", "side", "target")]
    y, t = 2*side-1, 2*slot-1
    h = t*y
    units = groups(rows)
    group = [units[k] for k in names]
    owners = defaultdict(list)
    for r in rows:
        owners[r["photo"], r["person"]].append(r)
    cells = Counter(str(s)+str(a) for s, a in zip(side, slot))
    complete = [v for v in names.values() if len(set(zip(side[v], slot[v]))) == 4]
    stats = counts(relation_links(text, photo, photo, t, h))
    _, words = scope(held, states, set(text))
    hit = {k: v == y for k, v in pred.items()}
    macro = {k: np.array([v[ids].mean() for ids in names.values()]) for k, v in hit.items()}
    scores = {k: dict(total=int(v.sum()), macro=float(macro[k].mean()),
                      ties=int((pred[k] == 0).sum())) for k, v in hit.items()}
    gaps = {}
    for k in scores:
        if k == "paired":
            continue
        delta = macro["paired"]-macro[k]
        independent = estimates(delta, list(names), .05)
        linked = estimates(delta, group, .05)
        gaps[k] = dict(pp=float(delta.mean()*100), ci=independent["ci"], linked_ci=linked["ci"],
                       gained=int((hit["paired"] & ~hit[k]).sum()),
                       hurt=int((~hit["paired"] & hit[k]).sum()))
    return dict(n=len(rows), nouns=len(names), photos=len(set(photo)), people=len(owners),
                repeated=int(len(rows)-len(set(photo))), complete_nouns=len(complete), cells=cells,
                owner_multiple=sum(len(v) > 1 for v in owners.values()),
                owner_opposite=sum(len({r["side"] for r in v}) == 2 for v in owners.values()),
                dual_nonoverlap=len({(r["photo"], r["person"]) for r in rows if r["flags"]["dual"]}),
                links=stats, lexical=words, scores=scores, comparisons=gaps,
                passed=all(gaps[k]["ci"][0] > 0 for k in GEOM))


def report_gap(x, y, groups):
    d = compare(x.astype(float)-y, groups)
    return dict(pp=d["pp"], ci=d["ci"])


def score_pairs(e, truth, clusters, hit):
    if not len(e):
        return dict(n=0)
    i, j, q = e.T
    _, first = np.unique(q, return_index=True)
    group = clusters[i[first]]
    require(np.array_equal(clusters[i], clusters[j]) and
            all(len(set(clusters[i[q == k]])) == 1 for k in set(q)), "split prompt")
    v = {k: aggregate((a[i] & a[j]).astype(float), q) for k, a in hit.items()}
    return dict(n=len(e), prompts=len(first), groups=len(set(group)),
                rates={k: float(x.mean()) for k, x in v.items()},
                gaps={k: report_gap(v["paired"], v[k], group) for k in v if k != "paired"})


def performance(pred, y, clusters, public, idx, h):
    hit = {k: v == y for k, v in pred.items()}
    scores = {k: dict(total=int(v.sum()), ties=int((pred[k] == 0).sum()),
                      left=int(v[y == -1].sum()), right=int(v[y == 1].sum())) for k, v in hit.items()}
    gaps = {k: dict(**report_gap(hit["paired"], v, clusters), gained=int((hit["paired"] & ~v).sum()),
                    hurt=int((v & ~hit["paired"]).sum())) for k, v in hit.items() if k != "paired"}
    edges = pairs(public, idx, y)
    paired = {k: score_pairs(edges[k], y, clusters, hit) for k in ("change", "keep")}
    use = h != 0
    text, photo, src = [np.array([r[key] for r in rows])[use] for rows, key in
                        ((public, "question"), (public, "sha"), (idx, "group"))]
    links = counts(relation_links(text, photo, src, (y*h)[use], h[use]))
    return dict(n=len(y), candidates=int(use.sum()), groups=len(set(clusters)), links=links,
                scores=scores, gaps=gaps, pairs=paired)


def gate(result):
    all_rows = result["all"]
    change, keep = (all_rows["pairs"][k] for k in ("change", "keep"))
    if min(change.get("groups", 0), keep.get("groups", 0)) < 2:
        return False
    return (all(all_rows["gaps"][k]["ci"][0] > 0 and change["gaps"][k]["ci"][0] > 0
                and keep["gaps"][k]["pp"] >= -1e-10 for k in COMPARE)
            and all(result[p]["gaps"]["BBh"]["pp"] >= -1e-10 for p in ("hand", "lower")))


def write(path, data):
    with path.open("x") as f:
        f.write(json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n")


def run(folder, base, archive, prior, fit, out):
    validate(fit)
    verify(folder, {"seal.json": DATA})
    out.mkdir()
    held, states = questions(base/"plan", prior)
    geom = {}
    for key in ("main", "offset"):
        rows = external(folder, key)
        p = values(fit/(key+".npz"), (*ARMS, "mean_hand", "WAF"), len(rows))
        geom[key] = summary(rows, held, states, p)
        print(key, geom[key]["passed"], geom[key]["scores"]["paired"])
    write(out/"external.json", geom)
    public, idx, folds, parts = plan(base)
    truth = labels(idx, ("hand",))+labels(idx, LOWER)
    clusters = components(public, idx)
    result = {}
    reference = {}
    for case in ("joint", "hand"):
        for model in MODELS:
            key = case+"_"+model
            p = values(fit/(key+".npz"), (*ARMS, "BBh", "old", "H", "raw", "ids", "h"), 609)
            ids, h = p.pop("ids"), p.pop("h")
            require(len(set(ids)) == 609 and len(set(ids[:240])) == 240 and
                    (parts[ids[:240]] == "hand").all() and
                    np.array_equal(ids[240:], np.flatnonzero(np.isin(parts, LOWER))) and
                    np.array_equal(reference.setdefault("ids", ids), ids) and
                    np.array_equal(reference.setdefault("h", h), h), "cohort")
            require(all(np.array_equal(v[h == 0], p["H"][h == 0]) for v in p.values()), "fallback")
            table = {}
            for part in ("all", "hand", "lower", *LOWER):
                use = (np.ones(609, bool) if part == "all" else np.isin(parts[ids], LOWER)
                       if part == "lower" else parts[ids] == part)
                ix = ids[use]
                table[part] = performance({k: v[use] for k, v in p.items()}, truth[ix], clusters[ix],
                                          [public[i] for i in ix], [idx[i] for i in ix], h[use])
            stats = [dict(train=r["n_train"], test=r["n_test"], links=r["groups"])
                     for r in load(fit/(key+".json"))]
            result[key] = dict(passed=gate(table), results=table, folds=stats)
            print(key, result[key]["passed"], table["all"]["scores"]["paired"])
    write(out/"mirror.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "base", "archive", "prior", "fit", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
