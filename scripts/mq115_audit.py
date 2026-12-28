"""Recount response branches and exact controls on the same sealed roster.

python -B scripts/mq115_audit.py MQ16 MQ65 RUN PIN NEW_JSON
"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from mq8_data import digest, dump, read
from mq30_data import plan, labels, LOWER
from mq61_score import array
from mq66_predict import PINS
from mq77_inputs import seal, load, MODELS
from mq77_policy import require
from mq111_audit import score
from mq114_audit import counts
from mq115_score import frozen, decoder, CONTRASTS


def scalar(d, i, key, votes, arm):
    if not d["gap"][i]:
        return d[key+"K"][i], "fixed"
    q, t, s = d["question"][i], d["track"][i], d["side"][i]
    anchor = t and d["keep"][i]
    if arm == "V" and s:
        return s, "single"
    if arm in ("P", "Q", "V"):
        use = q
    elif arm in ("T", "T_D"):
        use = t
    elif arm in ("A", "A_D"):
        use = anchor
    elif arm in ("X", "X_D"):
        use = q or anchor
    elif arm.startswith("G"):
        use = d["use_"+arm][i]
    else:
        require(arm in ("K", "S"), "unknown strategy")
        use = False
    if use:
        return votes[i], "pair"
    if s and arm not in ("K", "Q") and not arm.endswith("_D"):
        return s, "single"
    return d[key+"D"][i], "direct"


def check_random(d, key, y, report):
    for name, record in report["matched"][key].items():
        fixed = name == "X_fixed"
        pool = (d["track"] & ~d["question"]) if fixed else (d["track"] | d["question"])
        groups = defaultdict(list)
        for i in np.flatnonzero(pool):
            groups[d["part"][i], d["visible"][i]].append(i)
        correct = d[key+("_P" if fixed else "_S")] == y
        base = int(sum(correct & d["gap"]))
        change = (d[key+"votes"] == y).astype(int)-correct
        use = d["use_"+name[0]]
        dist = counts(groups.values(), change, use)
        require({str(k+base): n for k, n in dist.items()} == record["counts"], "random mass")
        if not fixed:
            for ix in groups.values():
                rank = sorted(ix, key=lambda i: (-d["quality"][i], d["ids"][i]))
                keep = set(rank[:sum(use[ix])])
                require(all(d["use_G"+name][i] == (i in keep) for i in ix), "rank")


def run(source, prev, run, pin, out):
    d = frozen(run/"blind", pin)
    info = seal(run/"blind", pin)
    seal(prev/"data", PINS["data"])
    report = load(run/"results.json")
    support = load(run/"blind/support.json")
    _, idx, _, parts = plan(source)
    np.testing.assert_array_equal(np.sort(d["ids"]), np.flatnonzero(np.isin(parts, LOWER)))
    y = labels(idx, LOWER)[d["ids"]]
    verify = {}
    for key in MODELS:
        folder = run/(key+"_raw")
        stats = seal(folder, info[key])["stats"]
        raw = {r["i"]: r["scores"] for r in read(folder/"scores.jsonl")}
        bank = array(prev/"data"/(key+"_bank.npz"))
        votes = np.zeros(len(y), int)
        for i, ident in enumerate(d["ids"]):
            if d["question"][i]:
                votes[i] = np.sign(sum(bank["question"][i]))*d["order"][i]
            elif d["track"][i]:
                votes[i] = np.sign(score(raw.pop(ident), int(d["order"][i])))
        require(not raw, "unused response")
        np.testing.assert_array_equal(votes, d[key+"votes"])
        for arm in decoder.ARMS:
            answers, sources = zip(*(scalar(d, j, key, votes, arm) for j in range(len(y))))
            np.testing.assert_array_equal(answers, d[key+"_"+arm])
            budget = support[key]["budget"][arm]
            for kind in ("single", "pair", "direct"):
                require(budget[kind] == sources.count(kind), "budget")
            n = sources.count("fixed")+int(sum(d[key+"more"]))+2*(budget["pair"]+budget["direct"])
            require(n == budget["inputs"], "total cost")
        for name, mask in (("all", np.ones(len(y), bool)), ("gap", d["gap"])):
            totals = report["samples"][name][key]
            good = {a: set(np.flatnonzero((d[key+"_"+a] == y) & mask)) for a in decoder.ARMS}
            require(totals["correct"] == {a: len(v) for a, v in good.items()}, "correct")
            for comparison in CONTRASTS:
                a, b = comparison.split("_")
                r = totals[comparison]
                require(len(good[a]-good[b]) == r["gain"] and len(good[b]-good[a]) == r["harm"],
                        "paired change")
        check_random(d, key, y, report)
        verify[key] = dict(decisions=len(y)*len(decoder.ARMS), controls=4, capture=stats)
    for arm, n in report["samples"]["all"]["joint_errors"].items():
        require(n == sum(a == b and b != t for a, b, t in zip(
            d["q4_"+arm], d["q8_"+arm], y, strict=True)), "joint errors")
    dump(out, dict(verified=verify, results=digest(run/"results.json")))
    print(verify)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prev", "run", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    run(*vars(cli.parse_args()).values())
