"""Rebuild MQ66 directly from MQ33 joints and raw scores, then verify grouped effects.

python -B scripts/mq66_verify.py BASE CAP RESP MQ65 ROOT NEW.json
Uses independent endpoint tests and direct comparison of palette log odds.
"""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from mq8_data import read, dump, digest
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import DATA, plan, decode
from mq61_score import array
from mq65_verify import raw, side, intervals


def quality(points, size, leg):
    xy = np.array(points)
    ok = np.all((xy[:, :2] >= 0) & (xy[:, :2] < size), axis=1)
    t = np.where(ok, xy[:, 2], -1.)
    if leg:
        return np.minimum(t[13:15], t[15:17])
    foot = t[17:23].reshape(2, 3)
    return np.minimum(foot[:, :2].max(axis=1), foot[:, 2])


def geometry(c, cap):
    code, gap = [], []
    for t, record, meta in zip(c["part"], read(cap/"raw.jsonl"), read(cap/"diagnostics.jsonl"), strict=True):
        size = record["boxes"][0][2:]
        ok = quality(record["joints"][0], size, t == "leg") >= .5
        code.append(int(ok[1])-int(ok[0]))
        sel = meta["selection"]["question"]["index"]
        q = quality(record["joints"][sel], size, t == "leg") if sel is not None else np.zeros(2)
        gap.append(q[1]-q[0])
    np.testing.assert_array_equal(code, c["side"])
    np.testing.assert_allclose(np.where(c["g"] != 0, gap, 0.), c["quality"])
    return np.array(code), side(np.array(gap))


def decisions(direct, scores, historic, c, unique, pose):
    d = side(direct)
    full = side(scores[:, 0].mean(1))
    alt = side(scores[:, 1].mean(1))
    missing = c["h"] == 0
    q, s = missing & (c["g"] != 0), unique != 0
    f = np.where(missing, d, full)
    coin = np.random.default_rng(20261226).choice([-1, 1], len(f))
    out = dict(D=d, F=f, B=historic["B"], BBh=historic["BBh"], Q=np.where(q, alt, f))
    for k, v in dict(S=unique, anti=-unique, left=-1, right=1, coin=coin).items():
        out[k] = np.where(s, v, f)
    for k, v in dict(P="S", I="anti", L="left", R="right", Z="coin").items():
        out[k] = np.where(q, alt, out[v])
    out["V"] = np.where(q & ~s, alt, out["S"])
    out["G"] = np.where(q, pose, out["S"])
    return out


def check_links(questions, index, y, pred, union, recorded):
    groups = defaultdict(list)
    for i, j in combinations(range(len(questions)), 2):
        if (questions[i]["question"] == questions[j]["question"] and
                questions[i]["options"] == questions[j]["options"] and
                index[i]["group"] != index[j]["group"] and questions[i]["sha"] != questions[j]["sha"]):
            tag = "keep" if y[i] == y[j] else "change"
            groups[tag+"_all"].append((i, j))
            if union[i] or union[j]:
                groups[tag+"_affected"].append((i, j))
    n = 0
    for label, row in recorded.items():
        links = groups[label]
        require(len(links) == row["n"], "link count")
        for name in row.keys()-{"n", "prompts"}:
            buckets = defaultdict(list)
            for i, j in links:
                buckets[questions[i]["question"]].append(pred[name][i] == y[i] and pred[name][j] == y[j])
            require(len(buckets) == row["prompts"], "prompt count")
            np.testing.assert_allclose([sum(map(sum, buckets.values())), np.mean(list(map(np.mean, buckets.values())))],
                                       row[name])
            n += 1
    return n


def run(base, cap, resp, prior, root, out):
    seal = load(root/"score/seal.json")
    verify(root/"score", {"results.json": seal["results"]})
    verify(root/"predictions", {"seal.json": seal["predictions"]})
    verify(root/"predictions", load(root/"predictions/seal.json")["files"])
    report = load(root/"score/results.json")
    c = array(root/"predictions/masks.npz")
    public, idx = plan(base)[:2]
    questions, index = [[a[i] for i in c["ids"]] for a in (public, idx)]
    with (DATA/"train_gold.jsonl").open("rb") as stream:
        gold = decode(stream, {r["id"] for r in index})
    y = np.array([gold[r["id"]] for r in index])
    unique, pose = geometry(c, cap)
    s = unique != 0
    q = (c["g"] != 0) & (c["h"] == 0)
    scopes = dict(all=np.ones(len(y), bool), single=s, recover=q, only_S=s & ~q,
                  only_Q=q & ~s, both=s & q, union=q | s, rest=(c["h"] == 0) & ~(q | s),
                  gap=c["h"] == 0, frame=c["h"] != 0, foot=c["part"] == "foot", leg=c["part"] == "leg")
    for name in ("lift", "forward", "other"):
        scopes[name] = s & (c["tag"] == name)
    result, pred = {}, {}
    for k, rec in report["models"].items():
        d, z = raw(cap, resp/k, c)
        historical = array(prior/"predictions"/(k+"_hash.npz"))
        p = decisions(d, z, historical, c, unique, pose)
        pred[k] = p
        saved = array(root/"predictions"/(k+".npz"))
        require(set(p) == set(saved), "methods")
        for arm, v in p.items():
            np.testing.assert_array_equal(v, saved[arm])
            for label, mask in scopes.items():
                require(sum(mask & (v == y)) == rec["counts"][label][arm], "count")
        count = 0
        for name, a in zip(("all", "single", "recover", "only_S", "only_Q", "both"), "PSQSQQ"):
            mask = scopes[name]
            comp = {b[3:]: x for b, x in rec["gaps"][name].items()}
            count += intervals(c["group"][mask], y[mask], {t: v[mask] for t, v in p.items()}, {a: comp})
        n = check_links(questions, index, y, p, q | s, rec["links"])
        result[k] = dict(decisions=len(p)*len(y), intervals=count, matched_metrics=n,
                         counts=len(p)*len(scopes))
        print(k, result[k])
    for name, mask in scopes.items():
        for arm, n in report["common_failures"][name].items():
            require(n == sum(mask & (pred["q4"][arm] != y) & (pred["q8"][arm] != y)), "common errors")
    dump(out, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "cap", "resp", "prior", "root", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
