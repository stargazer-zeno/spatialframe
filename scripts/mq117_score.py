"""Score the frozen MQ117 review lists on allowlisted MirrorQA training keys.

python -B scripts/mq117_score.py MQ16 BLIND PIN NEW_JSON
Produces full-cohort paired estimates and allocation diagnostics only.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq101_audit import paired, REPS, SEED
from mq113_score import truth
from mq116_ties import transitions
import mq117_decode as dec
import mq117_random as rand
from mq117_select import STATES, PARTS, QUOTA, OLD, PLAN

PAIRS = ("AV", "AC", "AB", "AP", "BP", "CV", "BV", "PV", "AK", "CP")


def snapshot(path, pin):
    meta = seal(path, pin)
    require(meta["code"] == digest(Path(dec.__file__)) and meta["protocol"] == digest(PLAN)
            and meta["previous"] == OLD, "stale votes")
    return array(path/"votes.npz")


def votes(d, a):
    return np.array([d[k+"_"+a] for k in dec.MODELS])


def metrics(z, y):
    hits = z == y
    return dict(correct=hits.sum(1).tolist(), unanswered=(z == 0).sum(1).tolist(),
                failed_together=int(sum(~hits.any(0))), wrong_side_together=int(sum((z == -y).all(0))),
                correct_together=int(sum(hits.all(0))))


def differences(d, y):
    v, direct = (votes(d, a) == y for a in ("V", "D"))
    diff = direct.astype(int)-v
    return np.vstack((diff, direct.any(0).astype(int)-v.any(0)))


def panels(d, y):
    pool = d["side"] != 0
    ix = dict(all=np.ones_like(pool), pool=pool)
    for part in PARTS:
        ix[part] = pool & (d["part"] == part)
    for key in STATES:
        ix[key] = d["state"] == key
    out = {}
    for name, mask in ix.items():
        group = d["group"][mask]
        summary = {a: metrics(votes(d, a)[:, mask], y[mask]) for a in dec.ARMS}
        out[name] = dict(n=int(sum(mask)), groups=len(set(group)), scores=summary,
                         checked={a: int(sum(d[a] & mask)) for a in dec.CHECKS})
    return out


def compare(d, y):
    out = {}
    for a, b in PAIRS:
        old, new = votes(d, b), votes(d, a)
        r = {}
        for k, x, z in zip(dec.MODELS, old, new, strict=True):
            t = paired(x, z, y, d["group"])
            details = transitions(x, z, y)
            require(t["net"] == details["net_binary"]+details["net_ties"], "ties")
            r[k] = dict(**t, **details)
        # Positive means fewer questions that none of the three answered correctly.
        any_old = np.where((old == y).any(0), 1, -1)
        any_new = np.where((new == y).any(0), 1, -1)
        r["fewer_joint"] = paired(any_old, any_new, np.ones_like(y), d["group"])
        out[a+"-"+b] = r
    return out


def allocation(d, y):
    delta = differences(d, y)
    pool = d["side"] != 0
    groups = [(np.flatnonzero(pool & (d["part"] == p)), QUOTA[p]) for p in PARTS]
    result = rand.exact(delta, groups, {a: d[a] for a in dec.CHECKS})
    # Fix every chosen non-tied position. Vary only exact boundary ties within part.
    fixed = d["A"] & ~d["tie"]
    sub = [(np.flatnonzero(fixed), int(sum(fixed)))]
    for p in PARTS:
        tie = d["tie"] & (d["part"] == p)
        if tie.any():
            sub.append((np.flatnonzero(tie), int(sum(tie & d["A"]))))
    alternatives = rand.exact(delta, sub, {"A": d["A"]})
    return result, alternatives


def main(source, blind, pin, out):
    require(not out.exists(), "existing report")
    d = snapshot(blind, pin)
    y = truth(source, d)
    random, boundary = allocation(d, y)
    report = dict(protocol=digest(PLAN), blind=pin, code=digest(Path(__file__)),
                  random_code=digest(Path(rand.__file__)), split="exposed_train", seed=SEED, draws=REPS,
                  models=list(dec.MODELS), evidence_verified=False, panels=panels(d, y), paired=compare(d, y),
                  random=random, boundary=boundary)
    dump(out, report)
    print("MirrorQA train", len(y), "model order", dec.MODELS, str(out.resolve()), digest(out))
    for a, row in report["panels"]["all"]["scores"].items():
        print(a, row["correct"], "joint failures", row["failed_together"])
    print("allocations", random["assignments"], boundary["assignments"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("blind", type=Path)
    cli.add_argument("pin")
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
