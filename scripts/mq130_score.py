"""Score the audited MQ130 policies against the historical training whitelist.

python -B scripts/mq130_score.py MQ16 MQ129 RUN LOCK_SHA NEW_JSON
Publish aggregate gains, agreement effects, group sensitivity and exact comparisons.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import answers, SEED, REPS
from mq121_score import summary
from mq123_frozen import NAMES
from mq124_score import compare
from mq129_audit import random_check
from mq129_score import matched
import mq130_audit as audit
from mq130_replay import M, METHODS, selected, BILL
from mq130_select import ARMS, PARTS

OLD = "33f4873ffaa613ece564e741d4974ddcafd49c048ac6971adeaa11f1e3d06df7"
same = np.testing.assert_array_equal


def frozen(prior, root, pin):
    folder = root/"blind"
    lock = seal(folder, pin)
    require(lock["code"] == digest(Path(audit.__file__)), "independent audit changed")
    d = selected(root, lock["selected"])
    seal(prior/"blind/M", M)
    base = array(prior/"blind/M/votes.npz")
    same(base["ids"], d["ids"])
    policies = {}
    for arm in ARMS:
        meta = seal(folder/arm, lock["files"][arm+"/seal.json"])
        require(meta["selected"] == lock["selected"] and meta["arm"] == arm, "wrong run")
        policies[arm] = array(folder/arm/"votes.npz")
    return d, base, policies


def net(a, b, y):
    return (b == y[:, None]).astype(int)-(a == y[:, None])


def breakdown(start, votes, y, mask):
    base = start[mask]
    accepted = votes["accepted"][mask]
    wrong = base != y[mask, None]
    require(np.all(wrong == wrong[:, :1]), "inconsistent free path")
    res = dict(n=len(base), found=int(sum(wrong[:, 0])), same_side=accepted.sum(0).tolist())
    for k in METHODS:
        v = votes[k][mask]
        change = net(base, v, y[mask])
        res[k] = dict(gain=(change > 0).sum(0).tolist(), harm=(change < 0).sum(0).tolist(),
                      unanswered=(v == 0).sum(0).tolist(), net=change.sum(0).tolist())
    mean, agree = votes["mean"][mask], votes["agree"][mask]
    same(agree, np.where(accepted, mean, base))
    delta = net(mean, agree, y[mask])
    res.update(blocked=(mean != agree).sum(0).tolist(), avoided_harm=(delta > 0).sum(0).tolist(),
               lost_gain=(delta < 0).sum(0).tolist())
    return res


def exact(values, strata, mask):
    groups = [(ix, int(mask[ix].sum())) for ix in strata]
    a = matched(values, groups, mask)
    b = random_check(values, strata, mask)
    require(all(a[k] == v for k, v in b.items()), "mismatched random distribution")
    return a


def random_control(d, orig, census, y, arm):
    take = d[arm]
    strata = [np.flatnonzero(d["C"] & (d["part"] == p)) for p in PARTS]
    result = dict(found=exact((orig[:, 0] != y).astype(int), strata, take))
    expected = sum(census["bill"][ix].mean(0)*take[ix].sum() for ix in strata)
    result["expected_extra"] = dict(zip(BILL, np.round(expected, 4).tolist(), strict=True))
    for k in METHODS:
        delta = net(orig, census[k], y)
        result[k] = {model: exact(delta[:, j], strata, take) for j, model in enumerate(NAMES)}
    return result


def score(d, base, policies, y):
    orig = base["votes"]
    res = dict(n=len(y), models=NAMES, groups=len(set(d["group"])), seed=SEED, repeats=REPS,
               M=summary(orig, y), arms={}, mix={})
    for a in ARMS:
        votes = policies[a]
        part = {p: breakdown(orig, votes, y, (d["part"] == p) & d[a]) for p in PARTS}
        review = breakdown(orig, votes, y, d[a])
        row = dict(parts=part, review=review, groups=len(set(d["group"][d[a]])))
        if a != "C":
            row["random"] = random_control(d, orig, policies["C"], y, a)
        for k in METHODS:
            v = votes[k]
            diff = compare(orig, v, y, d["group"], ci=True)
            same([m["net"] for m in diff["models"]], review[k]["net"])
            row[k] = dict(totals=summary(v, y), vs_M=diff)
        row["agree_vs_mean"] = compare(votes["mean"], votes["agree"], y, d["group"], ci=True)
        res["arms"][a] = row
    for k, m in dict(shared=d["R"] & d["X"], only_R=d["R"] & ~d["X"],
                     only_X=d["X"] & ~d["R"]).items():
        res["mix"][k] = breakdown(orig, policies["C"], y, m)
    return res


def main(source, prior, root, pin, out):
    d, base, policies = frozen(prior, root, pin)
    y, photos = answers(source, d["ids"])
    require(len(photos) == 609 and photos == set(d["sha"]), "training images")
    result = score(d, base, policies, y)
    old = load(prior/"results.json", OLD)
    require(result["M"] == old["totals"]["M"], "M reproduction")
    for a, k in (("R", "U"), ("C", "All")):
        r = result["arms"][a]["review"]
        ref = old["reviews"]["single"][k]
        same(r["n"], ref["n"])
        same([r["found"]]*3, ref["wrong"])
        for key, v in r["mean"].items():
            same(v, ref[key])
    dump(out, result)
    for a in ARMS:
        print(a, result["arms"][a]["review"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prior", "root", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(cli.parse_args()))
