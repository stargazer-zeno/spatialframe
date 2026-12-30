"""Recount MQ167 with bit sets, exhaustive permutations and scalar decisions.

python -B scripts/mq167_audit.py RUNS BLIND PIN FIT FIT_PIN SUMMARY NEW.json
Includes a separately identified post-score bound. No saved predictions change.
"""
import argparse
from itertools import permutations
from math import factorial
from pathlib import Path
import numpy as np
from mq8_data import dump, digest
from mq77_inputs import load
from mq77_policy import require
from mq101_audit import answers
from mq150_data import run, same
from mq167_lock import frozen, bind
from mq167_fit import fitted
from mq167_policy import NAMES, SEED, REPS


def exhaustive(x, y):
    """Enumerate orders lexicographically. For a fixed order each sign is separable."""
    n, width = x.shape
    live = (1 << n)-1
    def bits(mask):
        return sum(1 << int(i) for i in np.flatnonzero(mask))
    present = [bits(col != 0) for col in x.T]
    plus = [bits(col == y) for col in x.T]
    minus = [bits(-col == y) for col in x.T]
    best = -1
    for perm in permutations(range(width)):
        left, value = live, 0
        for j in perm:
            value += max((left & plus[j]).bit_count(), (left & minus[j]).bit_count())
            left &= ~present[j]
            if not left:
                break
        if value > best:
            best, order = value, perm
    rules, left = [], live
    for j in order:
        pos, neg = (left & plus[j]).bit_count(), (left & minus[j]).bit_count()
        rules.append((j, 1 if pos >= neg else -1))
        left &= ~present[j]
    return best, rules


def decisions(z, y, lists, summary):
    full, x = z["full"], z["x"]
    fixed = np.zeros_like(full)
    fixed[:, 0] = -1
    signatures = sorted(set(zip(z["kind"][z["active"]], z["part"][z["active"]])))
    norders, extra = 0, {}
    for path, part in signatures:
        key = path+"_"+part
        cols = list(range(0 if path == "depth" else 1, 8))
        mask = (z["kind"] == path) & (z["part"] == part)
        for f in range(5):
            te = mask & (z["fold"] == f)
            tr = mask & ~te
            obs = x[tr][:, cols]
            hits, rules = exhaustive(obs, y[tr])
            norders += factorial(len(cols))
            item = lists[f][key] if f < 4 else summary["in_sample_only"]["cells"][key]
            require(item["train"] == sum(tr) and hits == item["hits"] and
                    item["order"] == [[NAMES[cols[j]], s] for j, s in rules], "optimal order or tie")
            if f < 4:
                require(item["held"] == sum(te), "held count")
                for i in np.flatnonzero(te):
                    j, s = next((cols[j], s) for j, s in rules if x[i, cols[j]])
                    fixed[i] = [j, s, s*x[i, j]]
            else:
                # Post-score diagnostic only. Remove the known question sign from
                # the labels, giving the fixed order a free direction bit at test.
                upper, _ = exhaustive(obs, y[tr]*full[tr, 1])
                extra[key] = int(upper)
    return fixed, norders, extra


def recount(a, b, y):
    good = bad = diff = left = right = 0
    for new, old, truth in zip(a, b, y, strict=True):
        left += int(new == truth)
        right += int(old == truth)
        diff += int(new != old)
        good += int(new == truth and old != truth)
        bad += int(old == truth and new != truth)
    return dict(n=len(y), full=left, other=right, changed=diff, fixed=good, harmed=bad,
                net=left-right, missing=int(sum(a == 0)), other_missing=int(sum(b == 0)))


def draw(groups):
    levels = sorted(set(groups))
    members = [(groups == g).astype(int) for g in levels]
    p = len(levels)
    w = np.random.default_rng(SEED).multinomial(p, [1/p]*p, REPS)
    return w.astype(float) @ np.stack(members)


def check(summary, z, y, fixed):
    from mq167_score import slices
    full, x = z["full"], z["x"]
    active = z["active"]
    naive, positive = np.zeros_like(y), np.zeros_like(y)
    for i in np.flatnonzero(active):
        naive[i] = next(v for v in x[i] if v)
        positive[i] = x[i, full[i, 0]]
        require(positive[i]*full[i, 1] == full[i, 2], "original action")
    same(naive, z["naive"][:, 2])
    actions = dict(fixed=fixed[:, 2], naive=naive, positive=positive)
    sections = slices(z, fixed)
    same([sum(sections[k]) for k in ("active", "geometry", "depth", "no_foot", "no_up")],
         [214, 150, 64, 81, 127])
    require(set(sections) == set(summary["sections"]), "section names")
    verified = boot = 0
    for k, mask in {**sections, "total": np.ones(len(y), bool)}.items():
        total = k == "total"
        rec = summary["total"]["changes"] if total else summary["sections"][k]
        groups = z["group"][mask]
        if "ci_pp" in rec["fixed"]:
            weights = draw(groups)
        for tag, b in actions.items():
            r = rec[tag]
            if total:
                original = z["votes"]
                other = np.where(active[:, None], b[:, None], original)
                for key, pred in (("Full", original), (tag, other)):
                    same((pred == y[:, None]).sum(0), summary["total"]["counts"][key])
                    same((pred == 0).sum(0), summary["total"]["missing"][key])
                a, b = original[:, 0], other[:, 0]
            else:
                a, b = full[mask, 2], b[mask]
            gold = y[mask]
            c = recount(a, b, gold)
            for name, value in c.items():
                if not total or name in ("n", "net", "changed", "fixed", "harmed"):
                    require(r[name] == value, k+" "+tag+" "+name)
            verified += 1
            if "ci_pp" in r:
                v = weights @ ((a == gold).astype(int)-(b == gold).astype(int))
                limits = np.quantile(v/weights.sum(1)*100, [.025, .975])
                np.testing.assert_allclose(limits, r["ci_pp"], atol=1e-12, rtol=0)
                require(abs(r["delta_pp"] - c["net"]*100/len(gold)) < 1e-10
                        and len(set(groups)) == r["groups"], "point estimate")
                boot += 1
    return verified, boot


def audit(root, blind, pin, fit, fit_pin, result, out):
    require(not out.exists(), "new report only")
    z = frozen(blind, pin)
    for k, ref in bind(root).items():
        same(z[k], ref)
    fixed, lists = fitted(fit, fit_pin, pin)
    summary = load(result)
    y, _ = answers(run(root, "16_body"), z["ids"])
    votes, norders, extra = decisions(z, y, lists, summary)
    same(votes, fixed)
    counts, draws = check(summary, z, y, votes)
    info = dict(summary=digest(result), orders=norders, fits=25, decisions=int(sum(z["active"])),
                contrasts=counts, bootstraps=draws,
                post_score_given_sign=dict(cells=extra, max_fixed=sum(extra.values()), orders=norders//5))
    dump(out, info)
    print("exhaustive", norders, "orders confirmed", counts, "contrasts", draws, "intervals")
    print("post-score sign diagnostic", extra, sum(extra.values()))
    print("audit", digest(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "blind", "pin", "fit", "fit_pin", "result", "out"):
        cli.add_argument(key, type=str if "pin" in key else Path)
    args = cli.parse_args()
    audit(args.runs, args.blind, args.pin, args.fit, args.fit_pin, args.result, args.out)
