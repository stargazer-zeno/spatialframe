"""Independently audit sealed MQ100 heads, assignments and grouped scores.

python -B scripts/mq100_check.py H60 I61 J83 T84 Q4 Q8 MQ91 MQ16 FROZEN RESULTS NEW.json
Reuses verified readers. Rebuilds features, gradients, ranks and effects, then
runs the post-hoc fixed-list substitution with no additional fitting.
"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from mq8_data import DATA, digest, dump
from mq30_data import plan, decode, components
from mq61_score import array
from mq77_inputs import seal, load
from mq83_score import BLIND
from mq100_pose import hico, mirror, pins, FROZEN, PROTOCOL

AUDIT = "dc668777d39cd408dbf3620fa8d032a8171d56e7c852ec4dacdf29cdc8c47f22"
SEED = 20261228


def verify(ok, what):
    if not ok:
        raise ValueError(what)


def columns(raw, start):
    rows = []
    for logits, index in zip(raw, start, strict=True):
        z = logits[index]
        a, b = z[:2]
        margin = b-a
        right = np.logaddexp.reduce(z[4:6])-np.logaddexp.reduce(z[2:4])
        letter = np.logaddexp(a, b)
        direction = (-1)**int(index)
        d = margin*direction
        rows.append([margin, right, abs(margin), abs(right),
                     letter-np.logaddexp.reduce(z[2:6]), letter-np.logaddexp.reduce(z[6:]),
                     direction, d, d*right])
    x = np.array(rows)
    s = (x[:, 7] > 1e-12).astype(int)-(x[:, 7] < -1e-12)
    return x, s


def gradients(train, y, model):
    xs, outcomes = [], []
    for raw, pose, _ in train.values():
        for k in [0, 1]:
            x, s = columns(raw, [k]*len(y))
            xs.extend(x)
            for a, b, label in zip(s, pose, y, strict=True):
                reward = int(b == label)-int(a == label)
                outcomes.append([.5+.5*reward, int(a != label)])
    x = np.asarray(xs)
    std = x.std(axis=0)
    std[std == 0] = 1
    np.testing.assert_allclose(x.mean(0), model["mean"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(std, model["scale"], atol=1e-12, rtol=0)
    x = (x-x.mean(0))/std
    result = {}
    for name, target in zip(("benefit", "error"), np.array(outcomes).T):
        w = np.array(model["heads"][name]["weights"])
        z = w[0]+x @ w[1:]
        residual = (1/(1+np.exp(-z))-target)/4
        err = max(abs(np.r_[residual.sum(), residual @ x+w[1:]]))
        verify(err < 1e-8, "stationarity")
        result[name] = float(err)
    return result


@lru_cache(maxsize=2)
def weights(n):
    draws = np.random.default_rng(SEED).choice(n, size=(10000, n))
    w = np.zeros_like(draws, dtype=np.int16)
    np.add.at(w, (np.arange(10000)[:, None], draws), 1)
    return w


def interval(diff, group):
    keys = sorted(set(group))
    w = weights(len(keys))
    sizes = np.array([sum(group == k) for k in keys])
    changes = np.array([diff[group == k].sum() for k in keys])
    low, high = np.quantile(100*(w @ changes)/(w @ sizes), [.025, .975])
    return dict(net=int(diff.sum()), gain=int(sum(diff > 0)), harm=int(sum(diff < 0)),
                pp=round(float(diff.sum()/len(diff)*100), 4),
                ci=[round(float(x), 4) for x in (low, high)], positive=bool(low > 0))


def substitution(stop, direct, pose, state, ask, y):
    """Only the requested rows change between the three counterfactuals."""
    selected = np.where(ask, pose, stop)
    swapped = np.where(ask, direct, stop)
    def describe(mask):
        diff = (pose[mask] == y[mask]).astype(int)-(direct[mask] == y[mask])
        return dict(n=int(mask.sum()), gain=int(sum(diff > 0)), harm=int(sum(diff < 0)),
                    net=int(diff.sum()))

    delta = (pose == y).astype(int)-(stop == y)
    missed, spared = int(sum(delta[~ask] > 0)), int(sum(delta[~ask] < 0))
    verify(sum(pose == y)-sum(selected == y) == missed-spared, "regret")
    held = describe(ask)
    verify(held["net"] == sum(selected == y)-sum(swapped == y), "substitution")
    return dict(stop=int(sum(stop == y)), use_direct=int(sum(swapped == y)), inputs=len(y)+int(ask.sum()),
                use_pose=int(sum(selected == y)), missed=missed, spared=spared, called=held,
                uncalled=describe(~ask), by_route={name:describe(ask & (state == i))
                                                  for i, name in enumerate(("fallback","single","pair"))})


def panel(data, images, model, d, y, stats):
    raw, pose, state = data
    n = len(y)
    np.testing.assert_array_equal(d["state"], state)
    np.testing.assert_array_equal(d["request"], pose)
    direct = d["direct"]
    group = d["group"]
    priority = np.random.default_rng(SEED).permutation(n)
    orders = [int(v[-1], 16) >> 1 & 1 for v in images]
    extra = {}
    for tag, order in (("hash", orders), ("left", [0]*n), ("right", [1]*n)):
        row = stats[tag]
        x, stop = columns(raw, order)
        np.testing.assert_array_equal(stop, d[tag+"_stop"])
        scores = dict(uncertain=-abs(x[:, 0]), random=np.zeros(n))
        scaled = (x-model["mean"])/model["scale"]
        for key in ("benefit", "error"):
            w = np.asarray(model["heads"][key]["weights"])
            scores[key] = w[0]+scaled @ w[1:]
        delta = (pose == y).astype(int)-(stop == y)
        gain, harm = int(sum(delta == 1)), int(sum(delta == -1))
        a, b = int(sum(stop == y)), int(sum(pose == y))
        verify((len(set(group)), n, a, int(sum(stop == 0)), int(sum(direct == y)), int(sum(direct == 0)))
               == tuple(row[k] for k in ("groups","n","stop","stop_ties","direct_two","direct_ties")),
               "population")
        verify(row["full_E"] == dict(correct=b, pose=n, inputs=2*int(sum(state != 1)),
                                     ties=int(sum(pose == 0))), "fixed E")
        verify(row["all_gain"] == gain and row["all_harm"] == harm
               and (a+b)/2 == row["uniform_expected"]
               and row["oracle"] == a+min(gain,n//2)-max(0,harm-n//2), "bound")
        correct = {}
        for k, values in scores.items():
            ids = sorted(range(n), key=lambda i:(-values[i], priority[i]))[:n//2]
            mask = np.isin(np.arange(n), ids)
            np.testing.assert_array_equal(mask, d[tag+"_"+k])
            result = np.where(mask, pose, stop)
            correct[k] = (result == y).astype(int)
            counts = [int(sum(state[mask] == j)) for j in range(3)]
            cost = dict(pose=n//2, pair=counts[2], single=counts[1], fallback=counts[0],
                        inputs=n+counts[2]*2+counts[0], reserved=2*n)
            verify(row["policies"][k] == dict(cost=cost, correct=int(correct[k].sum()),
                   ties=int(sum(result == 0)), gain=int(sum(delta[mask] == 1)),
                   harm=int(sum(delta[mask] == -1)), unchanged=int(sum(delta[mask] == 0))), "policy")
            if tag == "hash" and n == 240:
                extra[k] = substitution(stop, direct, pose, state, mask, y)
        for k in ("uncertain", "error", "random"):
            verify(interval(correct["benefit"]-correct[k], group) == row["comparisons"][k],
                   "interval")
    return extra


def run(h, i, j, t, f, g, b, base, frozen, results, dest):
    stats = load(results)
    verify(digest(PROTOCOL.with_name("audit.md")) == AUDIT and not dest.exists(), "audit")
    meta = seal(frozen, stats["decisions"])
    verify(meta["source"] == pins() and stats["plan"] == pins()["plan"]
           and stats["seed"] == SEED and stats["draws"] == 10000, "pins")
    model = load(frozen/"model.json")
    versions = seal(j/"blind", BLIND)["versions"]
    seal(t/"blind", FROZEN)
    train, names, train_y = hico(h, j, t, (f, g), versions)
    err = gradients(train, train_y, model)
    for k, records in train.items():
        d = array(frozen/f"train_{k}.npz")
        np.testing.assert_array_equal(d["y"], train_y)
        np.testing.assert_array_equal(d["group"], array(j/"blind/transfer.npz")["group"])
        panel(records, names, model, d, train_y, stats["source_in_sample"][k])
    test, sha, ids, groups = mirror(i, j, t, b, names)
    public, idx, _, _ = plan(base)
    np.testing.assert_array_equal(groups, components(public, idx)[ids])
    keys = [idx[id_]["id"] for id_ in ids]
    path = DATA/"train_gold.jsonl"
    verify(digest(path) == load(DATA/"manifest.json")["outputs"][path.name], "answers")
    with path.open("rb") as stream:
        mapping = decode(stream, set(keys))
    y = np.array([mapping[key] for key in keys])
    extra, checks = {}, {}
    for k, records in test.items():
        d = array(frozen/f"mirror_{k}.npz")
        np.testing.assert_array_equal(d["group"], groups)
        z = stats["mirror"][k]
        extra[k] = panel(records, sha, model, d, y, z)
        checks[k] = {}
        for ref in ("uncertain", "error"):
            v = z["hash"]["comparisons"][ref]
            checks[k][ref] = v["net"] >= 0 if k == "iv" else (
                v["positive"] and v["net"] > 4 and all(z[a]["comparisons"][ref]["net"] >= 0
                                                       for a in ("left", "right")))
    verify(stats["gate"] == dict(passed=all(all(v.values()) for v in checks.values()),
                                 checks=checks), "gate")
    dump(dest, dict(audit=AUDIT, score=digest(results), assignments=60, intervals=45,
                    max_gradient=err, matched_lists=extra))
    print("Verified 60 lists and 45 intervals", err)
    for k, v in extra.items():
        print(k, v["benefit"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
