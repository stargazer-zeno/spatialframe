"""Score the locked MQ59 alternatives and restore identical answers on 86 photos.

python -B scripts/mq59_score.py MQ57 MQ58 INPUTS MQ8 Q4_RUN Q8_RUN NEW
Opens the label archive only after both model captures have been verified.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, read
from mq16_fit import load, require
from mq23_transfer import verify
from mq57_score import bootstrap, choose
from mq58_score import OLD, predict, decode
from mq59_capture import replay, code
from mq59_data import build, PROTOCOL, GEO

PRIOR = "c4569b08c13c7254dc2e9d9defbed1d36a62c82a40982c93147dca31901626a6"
METHODS = ("R", "A", "O", "W", "M", "U", "C", "S", "Z")
TESTS = ("U-W", "U-M", "W-R", "W-A", "S-W", "S-R", "S-A", "S-Z",
         "W-M", "M-R", "C-W", "U-A", "U-R", "S-U", "Z-A", "A-R")


def unary(z):
    require(z.shape == (2, 10) and np.isfinite(z).all(), "option scores")
    # 0 = yes means the marked wrist, 1 = no means its complement.
    return choose(((z[0, 1]-z[0, 0])+(z[1, 0]-z[1, 1]))/2)


def bind(old, prior, inputs):
    seal = load(inputs/"seal.json")
    verify(inputs, seal["files"])
    require(seal["geo"] == GEO and seal["code"] == code()["mq59_data.py"]
            and seal["protocol"] == digest(PROTOCOL), "inputs")
    jobs, table = build(old, prior)
    require(jobs == load(inputs/"jobs.json") and table == load(inputs/"map.json"), "proposal replay")
    for root, pin in ((prior, PRIOR), (old, OLD)):
        verify(root/"score", {"seal.json": pin})
        verify(root/"score", load(root/"score/seal.json")["files"])
    return jobs, table, load(old/"blind/views.json")


def assemble(jobs, table, truth, records, previous, z):
    votes = [predict(v) if j["kind"] == "pair" else unary(v) for j, v in zip(jobs, z, strict=True)]
    rows = []
    for i, (info, t, y, prev) in enumerate(zip(table, truth, records, previous, strict=True)):
        require(y["i"] == i and y["noun"] == prev["noun"] == t["name"] and y["side"] == prev["truth"],
                "row mapping")
        r = dict(i=i, noun=y["noun"], truth=y["side"], anchor=None, R=prev["R"])
        r.update(U=prev["U"], C=prev["C"])
        if not info:
            require(prev["U"] == prev["C"] == prev["R"], "unchanged controls")
            for k in ("A", "O", "W", "M", "S", "Z"):
                r[k] = dict(answer=prev["R"]["answer"])
        else:
            require(not prev["R"]["available"] and prev["U"]["available"], "mask")
            a, refs = info["anchor"], info["refs"]
            r.update(anchor=a, A=dict(answer=a), O=dict(answer=1-a))
            for k in ("W", "M"):
                r[k] = decode(refs[k], jobs, votes, t, y)
            for k in ("S", "Z"):
                j = refs[k][0]
                require(jobs[j]["sha"] == t["sha"] and jobs[j]["i"] == i, "unary mapping")
                x = votes[j]
                r[k] = dict(answer=x ^ a if x >= 0 else -1)
        rows.append(r)
    return rows


def paired(a, b, mask, groups):
    x = (a-b)[mask]
    g = groups[mask]
    return bootstrap(x, np.ones(len(g), dtype=bool), g)


def evaluate(rows):
    nouns = np.array([r["noun"] for r in rows])
    y = np.array([r["truth"] for r in rows])
    single = np.array([r["anchor"] is not None for r in rows])
    require(len(y) == 112 and single.sum() == 26 and len(set(nouns)) == 28 and
            all(len(set(g)) == 1 for g in nouns.reshape(28, 4)), "population")
    anchor = np.array([r["anchor"] for r in rows if r["anchor"] is not None])
    same = y[single] == anchor
    stats, hit = {}, {}
    for k in METHODS:
        ans = np.array([r[k]["answer"] for r in rows])
        hit[k] = (ans == y).astype(int)
        require(k == "R" or np.array_equal(hit[k][~single], hit["R"][~single]), "off-mask change")
        v = hit[k][single]
        stats[k] = dict(correct=int(hit[k].sum()), subset=int(v.sum()), ties=int(sum(ans < 0)),
                        all_four=int(hit[k].reshape(-1, 4).all(1).sum()),
                        anchor_correct=int(v[same].sum()), opposite_correct=int(v[~same].sum()),
                        picked_anchor=int((ans[single] == anchor).sum()))
        if k in ("U", "C", "W", "M"):
            eligible = [r[k] for r in rows if r["anchor"] is not None and r[k]["available"]]
            counts = Counter()
            for p in eligible:
                counts["located"] += int(p["located"])
                counts["located_identity"] += int(p["located"] and p["identity_ok"])
                counts["identity"] += int(p["identity_ok"])
                counts["action"] += int(p["action_ok"])
                if p["unique"] and p["action"] != -1:
                    counts["both_wrong"] += int(not p["action_ok"] and not p["identity_ok"])
                    counts["both_right"] += int(p["action_ok"] and p["identity_ok"])
                else:
                    counts["unresolved"] += 1
            stats[k]["geometry"] = dict(n=len(eligible), **counts)
    gaps = {}
    for name in TESTS:
        a, b = name.split("-")
        gaps[name] = {part: paired(hit[a], hit[b], mask, nouns)
                      for part, mask in (("all", np.ones(len(y), bool)), ("single", single))}
    return dict(stats=stats, gaps=gaps, single=int(single.sum()), groups=len(set(nouns[single])),
                anchor_truth=int(same.sum()), opposite_truth=int((~same).sum()))


def gate(models):
    rules = {"mean": ("U-W", "U-M"), "original": ("W-R", "W-A"), "unary": ("S-R", "S-A", "S-Z")}
    def passed(m, k):
        return all(m["gaps"][g]["all"]["ci"][0] > 0 for g in rules[k]) and (
            k != "unary" or m["gaps"]["S-W"]["all"]["pp"] > 0)
    return {k: all(passed(m, k) for m in models.values()) for k in rules}


def run(old, prior, inputs, archive, q4, q8, out):
    folders = dict(q4=q4, q8=q8)
    z = {k: replay(f, inputs/"jobs.json", archive, k) for k, f in folders.items()}
    jobs, table, truth = bind(old, prior, inputs)
    out.mkdir()
    models, costs = {}, {}
    for k, f in folders.items():
        rows = assemble(jobs, table, truth, load(old/"score"/(k+".json")),
                        load(prior/"score"/(k+".json")), z[k])
        dump(out/(k+".json"), rows)
        models[k] = evaluate(rows)
        timing = read(f/"scores.jsonl")
        s = load(f/"seal.json")
        costs[k] = dict(seconds=s["seconds"], peak_mib=s["peak_mib"], smoke=8, formal=2*len(timing),
                        forward=sum(a["seconds"] for a in timing), tokens=sum(sum(a["tokens"]) for a in timing))
        print(k, models[k]["groups"], models[k]["anchor_truth"],
              {a: t["correct"] for a, t in models[k]["stats"].items()})
    dump(out/"results.json", dict(models=models, costs=costs, gate=gate(models)))
    dump(out/"seal.json", dict(source={k: digest(f/"seal.json") for k, f in folders.items()},
         code=code() | {"mq59_score.py": digest(Path(__file__))}, files={n: digest(out/n) for n in
         ("q4.json", "q8.json", "results.json")}))
    print(gate(models), out/"results.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "prior", "inputs", "archive", "q4", "q8", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
