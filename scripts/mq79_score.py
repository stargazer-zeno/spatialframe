"""Score MQ79 frozen interventions on known training samples, not test answers.

python -B scripts/mq79_score.py BASE MQ61 MQ69 MQ72 RUN NEW
Keep the MQ72 M baseline as fallback and record the full paired predictions.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq69_score import truth
from mq77_inputs import seal, load, MODELS
from mq77_policy import require
from mq78_overlap import PRE, OBS
from mq79_predict import versions

POLICIES = ("semantic", "swapped", "H", "T", "C", "low", "left", "right", "head")


def breakdown(d, meta):
    masks = dict(all=np.ones(len(meta["group"]), bool), wording=meta["depth"],
                 rare=~meta["frequent"])
    live, rev = d["live"], d["reverse"]
    conditional = dict(available=live, triple=d["three"], reversal=rev, same=live & ~rev,
                       one=live & d["one"], multiple=live & ~d["one"],
                       no_top=live & ~d["frequent"], H=live & (d["axis"] == 1),
                       T=live & (d["axis"] == 2), board=live & (d["category"] == "board"),
                       step=live & (d["category"] == "step"), captured=np.ones(len(live), bool))
    for k, mask in conditional.items():
        a = np.zeros_like(masks["all"])
        a[d["ix"]] = mask
        masks[k] = a
    masks["fallback"] = ~masks["available"]
    return masks


def apply(d, prior):
    policies = dict(M=prior["M"], B=prior["F"], D=prior["D"])
    for k in POLICIES:
        z = prior["M"].copy()
        use = d[k] != 0
        require(not np.any(use & ~d["live"]), "support drift")
        z[d["ix"][use]] = d[k][use]
        policies[k] = z
    return policies


def pairs(x, b, y, groups, mask, ci):
    a = (x[mask] == y[mask]).astype(int)
    old = (b[mask] == y[mask]).astype(int)
    diff = a-old
    g, ix = np.unique(groups[mask], return_inverse=True)
    stats = dict(n=len(a), groups=len(g), gain=int((diff > 0).sum()), harm=int((diff < 0).sum()),
                 net=int(diff.sum()), tied=int((diff == 0).sum()))
    if ci and len(g) >= 2:
        count = np.bincount(ix)
        delta = np.bincount(ix, weights=diff)
        rng = np.random.default_rng(20261227)
        values = []
        for _ in range(20):
            s = rng.integers(len(g), size=(500, len(g)))
            values.extend(100*delta[s].sum(1)/count[s].sum(1))
        stats.update(pp=float(100*diff.mean()), ci=np.quantile(values, [.025, .975]).tolist())
    return stats


def summarize(policy, y, groups, masks):
    scores = {}
    for name, m in masks.items():
        scores[name] = dict(n=int(m.sum()), groups=len(set(groups[m])),
                            hits={k:int((m & (v == y)).sum()) for k, v in policy.items()})
        if name in ("all", "available", "reversal", "rare", "triple"):
            scores[name]["vs"] = {k:pairs(policy["semantic"], b, y, groups, m,
                                  name in ("all", "available") and k in ("swapped", "M", "H", "T", "C"))
                                  for k, b in policy.items() if k != "semantic"}
    live = scores["all"]["vs"]
    gate = dict(fixed=min(live[k]["net"] for k in ("H", "T")) >= 3,
                improvement=live["M"]["net"] > 0, swapped=live["swapped"]["ci"][0] > 0,
                no_top=min(scores["rare"]["vs"][k]["net"] for k in ("H", "T")) > 0)
    return dict(scores=scores, gate=gate)


def run(base, mq61, agent, prior, root, out):
    src = root/"decisions"
    cfg = seal(src, digest(src/"seal.json"))
    require(cfg["versions"] == versions() and cfg["data"] == digest(root/"data/seal.json"),
            "decisions provenance")
    seal(root/"data", cfg["data"])
    seal(prior/"predictions", PRE)
    seal(prior/"observe", OBS)
    d = array(src/"decisions.npz")
    meta = array(root/"data/meta.npz")
    audit = load(src/"audit.json")
    masks = breakdown(d, meta)
    _, targets = truth(base, mq61, agent)
    y, group, _, part = targets["mirror"]
    np.testing.assert_array_equal(group, meta["group"])
    np.testing.assert_array_equal(part, meta["part"])
    require(len(y) == 609 and len(set(group)) == 484, "fixed population")
    control = array(prior/"predictions/programs.npz")
    require((control["M"][meta["depth"]] == 0).all(), "original M scope")
    out.mkdir()
    results = {}
    shared = None
    for model in MODELS:
        records = array(prior/"predictions"/(model+".npz"))
        p = apply(d, records)
        require(all(np.isin(z, (-1, 1)).all() for z in p.values()), "nonbinary output")
        hit = p["semantic"][masks["available"]]
        if shared is not None:
            np.testing.assert_array_equal(shared, hit)
        shared = hit
        results[model] = summarize(p, y, group, masks)
        np.savez(out/(model+".npz"), **p)
        full = results[model]["scores"]["all"]
        require(full["hits"]["semantic"]-max(full["hits"][k] for k in ("H", "T"))
                <= audit["rows"]["all"]["upper"]["semantic"], "broke ceiling")
        print(model, "full", full["hits"], "vs M", full["vs"]["M"], results[model]["gate"])
        print("available", results[model]["scores"]["available"]["hits"])
    np.savez(out/"reference.npz", y=y, groups=group, **masks)
    result = dict(models=results, supported=audit["gate"],
                  proceed=audit["gate"] and all(all(z["gate"].values()) for z in results.values()))
    dump(out/"scores.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "mq61", "agent", "prior", "root", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
