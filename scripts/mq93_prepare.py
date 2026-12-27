"""Audit MQ93 measurement disagreement and rebuild metered R without answers.

python -B scripts/mq93_prepare.py BASE MQ69 MQ72 NEW
BASE is the MQ16 archive. Only coverage.json is public. The inputs and
per-question historical observations in bank.npz must stay local.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq16_fit import require
from mq25_score import sign
from mq30_data import plan, components
from mq61_score import array
from mq69_data import palette
from mq69_replay import policy
from mq72_agent import CUT, answer, programs
from mq72_observe import FIELDS, PARTS
from mq72_predict import sealed, MODELS

ROOT = Path(__file__).resolve().parents[1]/"reports/mq93_measure"
PLAN = "c94a4393735433337f3c30a057226b576298cdbbe4ae164c54baefd042dfd3bc"
PREV = "a9d1bc9c543169bbaa098568799241eea782666e52151748b96e5b5a977ca756"
THRESHOLDS = np.array([CUT.get(k, .035) for k in FIELDS])


def evidence(tools, strict=True):
    require(tools.ndim == 3 and tools.shape[1:] == (2, len(FIELDS)) and
            not np.isinf(tools).any(), "measurement dimensions")
    delta = tools[:, 1]-tools[:, 0]
    valid = np.isfinite(delta) & (np.abs(delta) > 1e-12)
    if strict:
        valid &= abs(delta) >= THRESHOLDS
    return np.where(valid, delta, 0.)


def split_audit(keys, fold):
    result = {}
    for k, v in keys.items():
        seen = {}
        for key, f in zip(v, fold, strict=True):
            require(seen.setdefault(key, f) == f, k+" leakage")
        result[k] = len(seen)
    return result


def counts(delta, group, mask):
    d = delta[mask]
    used = d != 0
    opposed = (d > 0).any(1) & (d < 0).any(1)
    return dict(n=len(d), usable=dict(zip(FIELDS, used.sum(0).tolist())),
                at_least_two=int((used.sum(1) >= 2).sum()), opposite=int(opposed.sum()),
                groups=len(set(group[mask][opposed])))


def enough(c):
    return (c["all"]["groups"] >= 40 and sum(c[k]["groups"] >= 10 for k in PARTS) >= 2
            and all(c["fold_"+str(i)]["groups"] > 0 for i in range(4)) and c["rest"]["groups"] >= 20)


def paid(screen, h, j, calls):
    """Two call phases are not palette indices. Do not read a skipped response."""
    require(np.array_equal(calls[:, 0], h != 0) and not np.any(calls[h != 0, 2]) and not np.any(calls[h == 0, 1]), "payment mask")
    a, b = [np.flatnonzero(calls[:, k]) for k in (0, 1)]
    require(np.isin(j, [0, 1]).all(), "palette")
    result = np.zeros(len(h))
    result[a] = screen[a, j[a]]
    result[b] = (result[b]+screen[b, 1-j[b]])/2
    require(np.isfinite(result).all(), "missing paid score")
    return result


def old_model(old, prior, bank, prog, key, sha):
    src = array(old/"data"/(key+"_mirror.npz"))
    ref = array(prior/"predictions"/(key+".npz"))
    h, swap = bank["h"], src["j"]
    np.testing.assert_array_equal(src["h"], h)
    np.testing.assert_array_equal(palette(sha), swap)
    r, calls, _ = policy(src, "hash", "R", np.zeros(15))
    m = paid(src["screen"], h, swap, calls)
    pair = h != 0
    np.testing.assert_array_equal(sign(m[pair])*h[pair], r[pair])
    np.testing.assert_array_equal(r, ref["R"])
    np.testing.assert_array_equal(answer(prog["M"], h, r), ref["M"])
    for k in ("R_calls", "M_calls"):
        np.testing.assert_array_equal(calls, ref[k])
    require(calls.sum(0).tolist() == [435, 325, 133] and int((~pair & ~calls[:, 2]).sum()) == 41,
            "historical budget")
    return {key+"_"+k: v for k, v in dict(m=m, R=r, M=ref["M"], more=calls[:, 1]).items()}


def run(base, old, prior, out):
    require(digest(ROOT/"protocol.md") == PLAN and digest(prior/"predictions/seal.json") == PREV,
            "protocol or prior")
    sealed(old, prior)
    public, index, folds, parts = plan(base)
    bank = array(prior/"observe/bank.npz")
    p = programs(bank)
    saved = array(prior/"predictions/programs.npz")
    for name in p:
        np.testing.assert_array_equal(p[name], saved[name])
    ids = array(old/"data/meta.npz")["ids"]
    sha = [public[i]["sha"] for i in ids]
    part, group, h, fold = (bank[k] for k in ("part", "group", "h", "fold"))
    for a, b in [(fold, folds[ids]), (part, parts[ids]), (group, components(public, index)[ids]),
                 (bank["text"], [public[i]["question"] for i in ids])]:
        np.testing.assert_array_equal(a, b)
    norm = ["".join(c for c in q.casefold() if c.isalnum()) for q in bank["text"]]
    counts_by_key = split_audit(dict(source=[index[i]["group"] for i in ids], sha=sha, group=group,
                                     stem=norm), fold)
    pair = h != 0
    hot = np.isin(p["code"], ["up", "raised_heel"]) & (p["P"] != 0)
    require((len(ids), len(set(ids)), len(set(sha)), pair.sum(), hot.sum(), len(set(group))) ==
            (609, 609, 609, 435, 112, 484) and np.isin(h, [-1, 0, 1]).all(), "panel")
    masks = dict(all=pair, rest=pair & ~hot, frequent=hot, no_rule=pair & (p["M"] == 0))
    masks.update({k: pair & (part == k) for k in PARTS})
    masks.update({"fold_"+str(i): pair & (fold == i) for i in range(4)})
    masks.update({"type_"+k: pair & (p["code"] == k) for k in np.unique(p["code"])})
    delta = evidence(bank["tools"])
    require(not delta[~pair].any(), "phantom measurements")
    strict = {k: counts(delta, group, mask) for k, mask in masks.items()}
    loose = {k: counts(evidence(bank["tools"], False), group, mask) for k, mask in masks.items()}
    extra = {}
    for k in MODELS:
        extra.update(old_model(old, prior, bank, p, k, sha))
    stats = dict(strict=strict, loose=loose, allowed=bool(enough(strict)), split=counts_by_key,
                 full_by_fold=np.bincount(fold).tolist(), paired_by_fold=np.bincount(fold[pair]).tolist(),
                 frequent_by_fold=np.bincount(fold[hot]).tolist(), budget=[435, 325, 133],
                 swap_disagreements=int((extra["q4_more"] != extra["q8_more"]).sum()))
    out.mkdir()
    np.savez(out/"bank.npz", ids=ids, h=h, part=part, fold=fold, group=group, norm=norm,
             text=bank["text"], delta=delta, hot=hot, rule=p["M"], **extra)
    dump(out/"coverage.json", stats)
    dump(out/"seal.json", dict(plan=PLAN, prior=PREV, code=digest(Path(__file__)),
                               files={k: digest(out/k) for k in ("bank.npz", "coverage.json")}))
    print((out/"coverage.json").resolve())
    print({k: [v["n"], v["opposite"], v["groups"]] for k, v in strict.items()})
    print("eligible for low-cost diagnostic", stats["allowed"], digest(out/"seal.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in "base old prior out".split():
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
