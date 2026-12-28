"""Independent MQ129 reference reconstruction, allocation and sensitivity audit.

python -B scripts/mq129_audit.py MQ16 MQ121 MQ122 MQ124 RUN RESULT_PIN NEW_JSON
Consume the locked decisions and training whitelist. Publish aggregate checks only.
"""
import argparse
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
from mq8_data import dump
from mq61_score import array
from mq77_inputs import load, seal
from mq101_audit import answers
from mq122_score import REF
from mq123_frozen import TABLE, NAMES
from mq129_select import MEASURES
from mq129_replay import BILL

same = np.testing.assert_array_equal


def polynomial(values, quota):
    """Enumerate counts by dynamic programming, including zero changes."""
    counts = [Counter() for _ in range(quota+1)]
    counts[0][0] = 1
    for n, v in enumerate(values):
        for j in range(min(quota, n+1), 0, -1):
            counts[j].update({k+int(v): count for k, count in counts[j-1].items()})
    assert sum(counts[-1].values()) == comb(len(values), quota)
    return counts[-1]


def random_check(v, strata, chosen):
    ways = Counter({0: 1})
    for ix in strata:
        p = polynomial(v[ix], int(chosen[ix].sum()))
        joint = Counter()
        for a, x in ways.items():
            for b, y in p.items():
                joint[a+b] += x*y
        ways = joint
    net = int(v[chosen].sum())
    n = sum(ways.values())
    return dict(actual=net, mean=round(sum(a*x for a, x in ways.items())/n, 6),
                tail_ge=round(sum(x for a, x in ways.items() if a >= net)/n, 8))


def audit(src, refdir, base, prior, root, pin, out):
    scores = load(root/"results.json", pin)
    seal(refdir/"blind", REF)
    ref = array(refdir/"blind/decisions.npz")
    seal(prior/"selected", MEASURES)
    obs = array(prior/"selected/measures.npz")
    d = array(root/"selected/selection.npz")
    for field in ("ids", "group", "part", "h"):
        same(ref[field], obs[field])
        same(ref[field], d[field])
    g, depth = obs["M"] != 0, ref["depth"] != 0
    side = ref["V"] == 2
    tool = dict(geometry=g, depth=depth, single=side & ~g)
    active = g | depth | side
    same(d["active"], active)
    chosen = np.zeros(len(active), bool)
    for k, m in tool.items():
        same(d["kind"] == k, m)
        order = sorted(np.flatnonzero(m), key=lambda n: (-d["scores"][n], n))
        chosen[order[:round(len(order)/5)]] = True
    same(chosen, d["chosen"])
    fields = np.where(ref["h"] != 0, "original", np.where(ref["V"] == 3, "restored", "direct"))
    fees = {v["i"]: v for v in load(base/"tokenwork/table.json", TABLE)["rows"]}
    q = [[sum(fees[i]["costs"][k][m]) for m in NAMES[:2]]
         for i, k in zip(d["ids"], fields, strict=True)]
    t = ref["tiles"]
    costs = np.column_stack((q, np.where(side, ref["D_cost"], ref["AV_cost"]),
                             2*t, np.where(fields == "direct", t, 2*t)))
    orig = np.where(g[:, None], obs["M"][:, None], ref["KV_vote"])
    full = np.where(side[:, None], ref["D_vote"], ref["AV_vote"])
    ledger = load(root/"budget.json")
    arms = dict(M=np.zeros_like(active), U=chosen, All=active)
    for arm, m in arms.items():
        run = array(root/"blind"/arm/"votes.npz")
        same(run["ids"], d["ids"])
        same(run["votes"], np.where(m[:, None], full, orig))
        bill = costs*(m | ~active)[:, None]
        same(bill, run["bill"])
        same(bill.sum(0), [ledger[arm][k] for k in BILL])
        same(ledger[arm]["inputs"], int(2*sum(m | ~active)))
    y, _ = answers(src, d["ids"])
    bad = (orig != y[:, None]).astype(int)
    delta = bad - (full != y[:, None])
    for a, m in arms.items():
        pred = np.where(m[:, None], full, orig)
        same((pred == y[:, None]).sum(0), scores["totals"][a]["correct"])
        same((pred == 0).sum(0), scores["totals"][a]["unanswered"])
        same((pred != y[:, None]).all(1).sum(), scores["totals"][a]["failed"])
    diag = {}
    for name, m in dict(eligible=active, **tool).items():
        take = chosen & m
        strata = [np.flatnonzero((d["part"] == part) & m & v)
                  for part in set(d["part"]) for v in tool.values() if np.any((d["part"] == part) & m & v)]
        groups = d["group"][take]
        for a, use in (("All", m), ("U", take)):
            r = scores["reviews"][name][a]
            same(r["wrong"], bad[use].sum(0))
            same(r["gain"], (delta[use] == 1).sum(0))
            same(r["harm"], (delta[use] == -1).sum(0))
            same(r["net"], delta[use].sum(0))
        change = delta[take]
        by_group = np.array([change[groups == g].sum(0) for g in np.unique(groups)])
        remaining = change.sum(0)-by_group
        tests = dict(found=random_check(bad[:, 0], strata, take))
        for j, model in enumerate(NAMES):
            tests[model] = random_check(delta[:, j], strata, take)
        if name == "eligible":
            for k, values in tests.items():
                r = scores["random"][k]
                for key, x in values.items():
                    assert x == (r if k == "found" else r["net"])[key]
        diag[name] = dict(groups=len(by_group), exact=tests, leave_one_min=remaining.min(0).tolist(),
                          leave_one_max=remaining.max(0).tolist())
    dump(out, dict(n=len(y), verified_votes=int(orig.size*3), verified_bills=len(y)*3,
                   random_and_fixed_list_group_sensitivity=diag))
    print(diag["single"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("src", "refdir", "base", "prior", "root", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    audit(**vars(cli.parse_args()))
