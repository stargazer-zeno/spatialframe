"""Freeze MQ120 order checks from pinned training observations without labels.

python -B scripts/mq120_decode.py MQ119 MQ57 MQ58 MQ60 MQ87 D4 D8 T4 T8 CAP87 NEW
Only support.json is aggregate. Keep margins, job indices and identities private.
"""
import argparse
from math import comb
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq60_capture import inputs
from mq61_score import array
from mq77_inputs import MODELS, SEALS, capture, load, seal
from mq77_policy import order, require, sign
from mq90_inputs import CROSS, CPOSE
from mq118_select import PANELS, QUOTA, TRANSFER, GEO

PLAN = Path(__file__).resolve().parents[1]/"reports/mq120_order/protocol.md"
LAST = "1bf386d9d2f9ffc17e818754154dbbc0412c0a4836f146e1fa0df5d94b11f6e3"
LIST = "30bea7b582e9b2490caf389adb37d5c22bcf8cd2cc056384c2a40cc3c1696f51"
CANDIDATES = dict(zip(PANELS, ([3, 4], [7, 12], [1, 1])))
same = np.testing.assert_array_equal


def previous(root):
    meta = seal(root/"blind", LAST)
    require(meta["selected"] == LIST, "previous list")
    seal(root/"selected", LIST)
    rows = load(root/"selected/rows.json")
    d = array(root/"blind/votes.npz")
    require(len(rows) == len(set(d["sha"])) == 422, "panel")
    for k in ("name", "panel", "state", "sha", "review", "kind"):
        same(d[k], [r[k] for r in rows])
    use = d["review"]
    same(d["kind"][use], ["conflict"]*30)
    same(d["S"][use], np.repeat(d["state"][use, None], 2, axis=1))
    for name in ("", "_tokens"):
        same(d["R"+name], np.where(use[:, None], d["D"+name], d["S"+name]))
    for p in PANELS:
        require(sum(use & (d["panel"] == p)) == QUOTA[p], "panel budget")
    return d, rows, meta["versions"]


def observations(first, original, second, crossed, runs, versions):
    seal(original/"geometry", GEO)
    seal(second/"pose", TRANSFER)
    seal(crossed/"pose", CPOSE)
    seal(crossed/"blind", CROSS)
    source = load(first/"score/seal.json", SEALS[0])["source"]
    transfer = load(second/"score/seal.json", SEALS[2])["captures"]
    cost = load(crossed/"blind/cost.json")
    jobs = [load(p) for p in (original/"geometry/inputs.json", second/"pose/jobs.json",
                              crossed/"pose/jobs.json")]
    banks, pins = {}, {}
    for j, model in enumerate(MODELS):
        for p, (src, pin, path, n) in enumerate((
                (runs[j], source[model], first/"blind/seal.json", 112),
                (runs[2+j], transfer[model], second/"pose/jobs.json", len(jobs[1])))):
            _, _, rev = capture(src, pin, model, path, n)
            require(rev == versions[model], "model revision")
            banks[p, j] = read(src/"scores.jsonl")
        root = runs[4]/model
        seal(root, cost[model]["seal"])
        require(load(root/"config.json")["revision"] == versions[model], "crossed revision")
        data = read(root/"scores.jsonl")
        require(len(data) == 68 and all(r["i"] == i for i, r in enumerate(data)), "crossed order")
        banks[2, j] = data
        pins[model] = [source[model], transfer[model], cost[model]["seal"]]
    return jobs, banks, pins


def recover(d, rows, jobs, banks):
    raw = np.zeros((len(rows), 2, 2))
    for i in np.flatnonzero(d["review"]):
        r = rows[i]
        p = PANELS.index(r["panel"])
        v = jobs[p][r["direct"]]
        require(all(r[k] == v[k] for k in ("name", "sha", "size", "person"))
                and (r["direct"] == r["i"] if p == 0 else v["i"] == r["i"] and not v["points"]),
                "direct job")
        _, expected = inputs(dict(v, i=r["i"], points=[]))
        for j in range(2):
            item = banks[p, j][r["direct"] if p == 1 else r["i"]]
            rec = item["arms"]["D"] if p == 2 else item
            stamps = item["stamps"]["D"] if p == 2 else item["stamp"][:2]
            require(stamps == expected and len(rec["tokens"][:2]) == 2
                    and sum(rec["tokens"][:2]) == d["R_tokens"][i, j], "prompt or cost")
            raw[i, j] = order([rec["scores"][:2]], choice=True)[0]
    same(sign(raw[d["review"]].mean(2)), d["R"][d["review"]])
    return raw


def decide(s, margins, review, panel, sha):
    """One model at a time. Pooled batch ranks never set U's decisions."""
    avg = margins.mean(1)
    proposed = review & (sign(avg) == -s)
    accept = review & (sign(margins) == -s[:, None]).all(1)
    require((np.abs(s[review]) == 1).all() and not (accept & ~proposed).any(), "proposal")
    strong = np.zeros_like(accept)
    for p in np.unique(panel[review]):
        pool = np.flatnonzero(proposed & (panel == p))
        k = int(accept[pool].sum())
        pick = sorted(pool, key=lambda i: (-abs(avg[i]), sha[i]))[:k]
        strong[pick] = True
    return proposed, accept, strong


def support(d, ids):
    use = ids & d["review"]
    out = dict(n=int(ids.sum()), review=int(use.sum()), detector=int(d["query"][ids].sum()))
    for j, m in enumerate(MODELS):
        pool, accept, strong = (d[k][ids, j] for k in ("proposed", "accept", "strong"))
        n, k = int(pool.sum()), int(accept.sum())
        same(k, strong.sum())
        v = sign(d["margins"][use, j])
        out[m] = dict(proposals=n, accepted=k, blocked=n-k, overlap=int((accept & strong).sum()),
                      order_tie=int((v == 0).any(1).sum()), opposed=int((v.prod(1) == -1).sum()),
                      inputs=int(2*(d["R_tokens"][ids, j] > 0).sum()),
                      tokens=int(d["R_tokens"][ids, j].sum()), assignments=str(comb(n, k)))
    return out


def main(last, first, original, second, crossed, runs):
    old, rows, versions = previous(last)
    jobs, banks, pins = observations(first, original, second, crossed, runs[:-1], versions)
    d = {k: old[k] for k in ("S", "R", "D", "R_tokens", "S_tokens", "query", "state",
                              "name", "panel", "sha", "review")}
    d["margins"] = recover(old, rows, jobs, banks)
    masks = [decide(d["S"][:, j], d["margins"][:, j], d["review"], d["panel"], d["sha"])
             for j in range(2)]
    for k, cols in zip(("proposed", "accept", "strong"), zip(*masks), strict=True):
        d[k] = np.column_stack(cols)
    same(d["proposed"], d["R"] != d["S"])
    for arm, key in (("U", "accept"), ("M", "strong")):
        d[arm] = np.where(d[key], d["R"], d["S"])
    report = {p: support(d, d["panel"] == p) for p in PANELS}
    for p in PANELS:
        same([report[p][m]["proposals"] for m in MODELS], CANDIDATES[p])
    same(2*(d["R_tokens"] > 0).sum(0), [700, 700])
    require(d["query"].sum() == 99, "detection budget")
    out = runs[-1]
    out.mkdir()
    np.savez(out/"votes.npz", **d)
    dump(out/"support.json", report)
    dump(out/"seal.json", dict(previous=LAST, plan=digest(PLAN), code=digest(Path(__file__)),
                               versions=versions, observations=pins,
                               files={p.name: digest(p) for p in out.iterdir()}))
    for k, v in report.items():
        print(k, [tuple(v[m][f] for f in ("proposals", "accepted", "overlap", "assignments")) for m in MODELS])
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "last first original second crossed".split():
        parser.add_argument(name, type=Path)
    parser.add_argument("runs", nargs=6, type=Path)
    main(**vars(parser.parse_args()))
