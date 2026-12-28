"""Recount the MQ122 input budget and verify paired misses by independent sets.

python -B scripts/mq122_audit.py MQ16 MQ72 MQ121 RUN TOKEN_TABLE RESULT_PIN NEW
Only aggregate comparisons are written. Requires sealed training archives.
"""
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq72_agent import parse, execute
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import answers
from mq122_score import REF
import mq122_tokens

OBS = "aadc26a9347f6f8c55cc771f112660a6c41a24eeec3c130ca0b2707503ba78f7"


def ledger(table, cost, rows, old, full):
    require(cost["code"] == digest(Path(mq122_tokens.__file__)), "tokenizer version")
    bank = {r["i"]: r for r in load(table, cost["table"])["rows"]}
    trials = dict(KV=Counter(), lazy=Counter())
    for n, row in enumerate(rows):
        v = bank.pop(row["i"])
        require(row["sha"] == v["sha"], "image")
        base = ["direct", "original", "single", "restored"][old["V"][n]]
        for key, kind in (("KV", base), ("lazy", row["kind"])):
            if kind in ("geometry", "single", "depth"):
                continue
            require(base == kind, "arm changed")
            item = v["costs"][kind]
            trials[key].update(dict(inputs=2, q4=sum(item["q4"]), q8=sum(item["q8"]),
                             iv_tokens=int(old["KV_cost"][n]), iv_tiles=int(2*old["tiles"][n]),
                             iv_encoded=int(old["tiles"][n])*(1+(kind != "direct"))))
    require(not bank, "unused token entries")
    for k, v in full.items():
        if k in trials["KV"]:
            require(trials["KV"][k] == v, "previous cost")
    for k in ("inputs", "q4", "q8"):
        require(cost["total"][k] == trials["lazy"][k], "length mismatch")
    return trials


def recount(first, second, subset, counts, g):
    a, b = first & subset, second & subset
    changes = Counter(g[i] for i in b-a)
    delta = Counter(g[i] for i in b)
    delta.subtract(g[i] for i in a)
    effects = [len(b)-len(a)-delta[k] for k in {g[i] for i in subset}]
    facts = dict(n=len(subset), before=len(a), after=len(b), both=len(a & b),
                 new=len(b-a), rescued=len(a-b), net=len(b)-len(a), new_groups=len(changes),
                 max_new=max(changes.values(), default=0),
                 net_leave_one=[min(effects), max(effects)] if len(effects) > 1 else None)
    require(all(counts[k] == v for k, v in facts.items()), "miss counts or group effect")


def main(source, observe, prior, run, table, pin, out):
    result = load(run/"results.json", pin)
    seal(prior/"blind", REF)
    d = array(prior/"blind/decisions.npz")
    seal(observe/"observe", OBS)
    obs = array(observe/"observe/bank.npz")
    for k in ("h", "part", "group"):
        np.testing.assert_array_equal(obs[k], d[k])
    info = seal(run/"blind", result["blind"])
    plan = seal(run/"paid", info["paid"])
    seal(run/"selected", plan["selected"])
    rows = load(run/"selected/rows.json")
    cost = load(run/"cost.json")
    require(cost["selected"] == digest(run/"selected/rows.json"), "cost alignment")
    old = load(prior/"blind/budget.json")["arms"]["KV"]["all"]
    trials = ledger(table, cost, rows, d, old)
    for k, v in load(run/"blind/budget.json")["all"].items():
        if k != "n":
            require(v == trials["lazy"][k], "IV cost")
    packet = {r["i"]: r for r in load(run/"paid/paid.json")}
    ballots = []
    for n, r in enumerate(rows):
        code = parse(obs["text"][n])
        loose, strict = [execute(code, obs["tools"][n], flag) for flag in (False, True)]
        require(r["code"] == code and r["support"] == bool(loose)
                and strict*d["h"][n] == d["rule"][n], "tool or frequency proxy")
        if r["i"] in packet:
            response = packet.pop(r["i"])
            value = [0 if abs(x+y) <= 2e-12 else r["order"]*(1 if x+y > 0 else -1)
                     for x, y in response["margins"]]
        else:
            value = [r["vote"]]*3
        ballots.append(value)
    require(not packet, "unexpected scores")
    np.testing.assert_array_equal(ballots, d["KV_vote"])
    np.testing.assert_array_equal(ballots, array(run/"blind/decisions.npz")["values"])
    y, _ = answers(source, d["ids"])
    miss = {k: {n for n, v in enumerate(d[k+"_vote"]) if y[n] not in v} for k in result["scores"]}
    all_rows = set(range(len(rows)))
    checked = 0
    for key, counts in result["changes"].items():
        a, b = key.split("-")
        recount(miss[a], miss[b], all_rows, counts, d["group"])
        checked += 1
    for kind, stats in result["routes"].items():
        for part, counts in stats.items():
            if part in ("flagged", "outside"):
                continue
            chosen = {n for n, r in enumerate(rows) if r["kind"] == kind and part in ("all", r["part"])}
            recount(miss["L"], miss["KV"], chosen, counts, d["group"])
            checked += 1
    require(len(rows) == 609 and trials["lazy"]["inputs"] < trials["KV"]["inputs"], "acceptance")
    dump(out, dict(costs=trials, comparisons=checked, verified_votes=len(rows)*3,
                   result=pin, tools=len(rows), packet_rows=trials["lazy"]["inputs"]//2))
    print(load(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "observe", "prior", "run", "table", "pin", "out"):
        p.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(p.parse_args()))
