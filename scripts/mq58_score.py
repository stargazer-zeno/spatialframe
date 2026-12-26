"""MQ58 label access after both blinded archives have sealed.

python -B scripts/mq58_score.py MQ57 GEOMETRY MQ8 Q4_RUN Q8_RUN NEW
The old direct and privileged predictions are fixed references, not model inputs.
"""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, read
from mq16_fit import require, load
from mq23_transfer import verify
from mq57_score import bootstrap, choose
from mq58_capture import replay, code
from mq58_pose import METHODS, PROTOCOL, project, build

OLD = "e7196910cd5e6ed53a25d8f9a8cda5fe80ad8a4fe60f004ef10d65e1c5152a28"
ALL = (*METHODS, "D", "P")


def predict(v):
    require(v.shape == (2, 10) and np.isfinite(v).all(), "logits")
    delta = np.logaddexp(v[:, 8], v[:, 9])-np.logaddexp(v[:, 6], v[:, 7])
    return choose((delta[0]-delta[1])/2)


def bind(old, geo):
    meta = load(geo/"seal.json")
    verify(geo, meta["files"])
    require(meta["code"] == code()["mq58_pose.py"] and meta["protocol"] == digest(PROTOCOL), "geometry")
    data, arms = project(old)
    mirrored = [p[9:11] for p in load(geo/"flipped.json")]
    jobs, mapping, coverage = build(data, arms, mirrored)
    require(data == load(geo/"inputs.json") and jobs == load(geo/"jobs.json") and
            mapping == load(geo/"map.json") and coverage == load(geo/"coverage.json"), "replay")
    verify(old/"score", {"seal.json": OLD})
    verify(old/"score", load(old/"score/seal.json")["files"])
    return jobs, mapping, load(old/"blind/views.json")


def match(points, truth):
    costs = [[math.dist(a, b) for b in truth] for a in points]
    swap = choose(costs[0][0]+costs[1][1]-costs[0][1]-costs[1][0])
    if swap < 0:
        return -1, False
    return swap, 2*max(costs[0][swap], costs[1][1-swap]) < math.dist(*truth)


def decode(ref, jobs, votes, truth, record):
    if ref is None:
        return dict(available=False, answer=record["direct"])
    index, left = ref
    job = jobs[index]
    require(job["i"] == record["i"] and job["sha"] == truth["sha"] and left in (0, 1), "map")
    action = votes[index]
    swap, ok = match(job["points"], truth["points"])
    return dict(available=True, answer=action ^ left if action >= 0 else -1,
                unique=swap >= 0, located=ok, left=left, action=action, swap=swap,
                identity_ok=swap >= 0 and (swap ^ left) == record["left"],
                action_ok=swap >= 0 and action >= 0 and (swap ^ action) == record["target"])


def table(rows, method, mask):
    c = Counter()
    for row, use in zip(rows, mask, strict=True):
        if not use:
            continue
        hit = row[method]["answer"] == row["truth"]
        p = row[method]
        c["n"] += 1
        c["correct"] += int(hit)
        c["ties"] += int(p["answer"] == -1)
        if method in METHODS:
            if not p["available"]:
                c["fallback"] += 1
                c["fallback_correct"] += int(hit)
                continue
            c["used"] += 1
            c["strict"] += int(hit)
            c["unique"] += int(p["unique"])
            c["located"] += int(p["located"])
            c["located_identity"] += int(p["located"] and p["identity_ok"])
            c["identity"] += int(p["identity_ok"])
            c["action"] += int(p["action_ok"])
            if p["unique"] and p["action"] >= 0:
                a, h = p["action_ok"], p["identity_ok"]
                c["both_right"] += int(a and h)
                c["both_wrong"] += int(not a and not h)
                c["action_only_wrong"] += int(not a and h)
                c["identity_only_wrong"] += int(a and not h)
                require(hit == (a == h), "parity")
            else:
                c["unresolved"] += 1
    if method in METHODS:
        for k in ("used", "strict", "fallback", "fallback_correct", "located_identity", "unresolved"):
            c[k] += 0
        require(c["used"]+c["fallback"] == c["n"] and c["correct"] == c["strict"]+c["fallback_correct"],
                "denominator")
    return dict(c)


def evaluate(prior, jobs, mapping, truth, votes):
    rows = []
    for i, (rec, m, t) in enumerate(zip(prior, mapping, truth, strict=True)):
        require(rec["i"] == m["i"] == i and rec["noun"] == t["name"] and
                rec["side"] == rec["target"] ^ rec["left"], "panel")
        direct = rec["direct"]
        privileged = (rec["action"] ^ rec["pose"] if min(rec["action"], rec["pose"]) >= 0 else direct)
        preds = {k: decode(m["refs"][k], jobs, votes, t, rec) for k in METHODS}
        rows.append(dict(**preds, D=dict(answer=direct), P=dict(answer=privileged),
                         truth=rec["side"], noun=rec["noun"], status=m["status"]))
    names = [r["noun"] for r in rows]
    require(len(rows) == 112 and len(set(names)) == 28 and names == sorted(names)
            and set(Counter(names).values()) == {4}, "groups")
    full = np.ones(len(rows), dtype=bool)
    recovered = np.array([r["status"] == "recovered" for r in rows])
    rejected = np.array([not r["C"]["available"] and r["U"]["available"] for r in rows])
    scores = {k: np.array([int(r[k]["answer"] == r["truth"]) for r in rows]) for k in ALL}
    stats = {k: table(rows, k, full) | dict(all_four=int(scores[k].reshape(-1, 4).all(1).sum()))
             for k in ALL}
    gaps = {a+"-"+b: bootstrap(scores[a]-scores[b], full, names) for a, b in
            (("C", "D"), ("C", "R"), ("C", "F"), ("C", "U"), ("C", "P"),
             ("R", "D"), ("R", "P"), ("F", "D"), ("U", "D"))}
    subsets = {g: {k: table(rows, k, mask) for k in ALL} for g, mask in
               (("recovered", recovered), ("rejected", rejected))}
    return dict(overall=stats, gaps=gaps, subsets=subsets), rows


def gate(models):
    def check(m):
        r = m["subsets"]["recovered"]["C"]
        s = m["overall"]["C"]
        return dict(coverage=s["used"] >= .8*s["n"], alignment=2*r["located_identity"] > r["n"],
                    unfiltered=m["gaps"]["C-U"]["pp"] > 0,
                    **{k: m["gaps"]["C-"+k]["ci"][0] > 0 for k in ("D", "R", "F")})
    checks = {k: check(m) for k, m in models.items()}
    return dict(checks=checks, advance=all(all(c.values()) for c in checks.values()),
                raw_supported=all(m["gaps"]["R-D"]["ci"][0] > 0 for m in models.values()))


def run(old, geo, archive, q4, q8, out):
    folders = dict(q4=q4, q8=q8)
    scores = {k: replay(p, geo/"jobs.json", archive, k) for k, p in folders.items()}
    jobs, mapping, truth = bind(old, geo)
    out.mkdir()
    result, cost = {}, {}
    for k, z in scores.items():
        prior = load(old/"score"/(k+".json"))
        votes = [predict(v) for v in z]
        result[k], rows = evaluate(prior, jobs, mapping, truth, votes)
        dump(out/(k+".json"), rows)
        summary = load(folders[k]/"seal.json")
        timing = read(folders[k]/"scores.jsonl")
        cost[k] = dict(seconds=summary["seconds"], peak_mib=summary["peak_mib"],
                       forward=sum(x["seconds"] for x in timing), inputs=2*len(z), smoke=8,
                       tokens=sum(sum(x["tokens"]) for x in timing))
        print(k, {m: v["correct"] for m, v in result[k]["overall"].items()}, result[k]["gaps"]["C-R"])
    decision = gate(result)
    print(decision)
    dump(out/"results.json", dict(models=result, decision=decision, cost=cost,
                                  pose_seconds=load(geo/"seal.json")["seconds"]))
    dump(out/"seal.json", dict(source={k: digest(p/"seal.json") for k, p in folders.items()},
         code=code() | {"mq58_score.py": digest(Path(__file__))}, files={n: digest(out/n) for n in
         ("q4.json", "q8.json", "results.json")}))
    print(out/"results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "geo", "archive", "q4", "q8", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
