"""Score sealed MQ27 actions at fixed image settings on exposed MQ8 training data.

Usage: python -B scripts/mq27_compare.py MQ8 MQ16 VIEWS NEW.json.
No training, held-out QA access or per-example publication.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import DATA, digest, dump, read
from mq16_data import SIDE
from mq16_fit import load, require
from mq16_score import Cluster, DRAWS
from mq23_transfer import verify
from mq25_data import MODELS, SEED
from mq27_views import plan, provenance


def interaction(bootstrap, diff, hand):
    """Compare switching advantages in the two order strata using the same draws."""
    rates, draws = [], []
    for level in (1, -1):
        sel = hand == level
        if not sel.any():
            return dict(valid=0, gap_pp=None, ci_pp=None)
        groups = bootstrap.idx
        size = bootstrap.w.shape[1]
        den = bootstrap.w @ np.bincount(groups[sel], minlength=size)
        num = bootstrap.w @ np.bincount(groups[sel], weights=diff[sel], minlength=size)
        rates.append(float(diff[sel].mean()))
        draws.append(np.divide(num, den, out=np.full_like(den, np.nan), where=den > 0))
    x = 100*(draws[0]-draws[1])
    valid = x[np.isfinite(x)]
    return dict(valid=len(valid), gap_pp=100*(rates[0]-rates[1]),
                ci_pp=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None)


def evaluate(pred, select, group, q, y):
    hand = pred["hand"][select]
    rare, valid = hand > 0, hand != 0
    n = int(rare.sum())
    low = pred["low_"+group]
    require(low.shape == hand.shape and low.sum() == n and not (low & ~valid).any(), "low budget")
    v = {k: pred[k][select] for k in ("A", "B", "O", "R", "F")}
    v["low"] = np.where(low, v["B"], v["A"])
    first = pred["first"][select]
    hit = {k: a == y for k, a in v.items()}
    use_b = {"A": np.zeros(len(y), bool), "B": valid, "O": hand < 0, "R": rare, "F": valid, "low": low}
    sensitivity = {}
    for k, a in v.items():
        ties = a == 0
        alt = np.where(ties & ~use_b[k], first, a)
        sensitivity[k] = dict(ties=int(ties.sum()), half=float(hit[k].sum()+.5*ties.sum()),
                              first=int((alt == y).sum()))
    boot = Cluster(q)
    pairs = {k+"_A": boot.diff(h, hit["A"]) for k, h in hit.items() if k != "A"}
    pairs["R_B"] = boot.diff(hit["R"], hit["B"])
    diff = hit["B"].astype(int)-hit["A"]
    strata = {}
    for key, u in (("rare", rare), ("usual", hand < 0), ("missing", ~valid)):
        strata[key] = dict(n=int(u.sum()), gains=int((diff[u] > 0).sum()),
                           losses=int((diff[u] < 0).sum()), prompts=len(set(q[u])),
                           correct={k: int(a[u].sum()) for k, a in hit.items()})
    require(np.array_equal(hit["R"].astype(int)-hit["A"], diff*rare) and
            np.array_equal(hit["O"].astype(int)-hit["A"], diff*(hand < 0)), "switch identity")
    rng = np.random.default_rng(SEED)
    pool = diff[valid]
    random = np.array([rng.choice(pool, n, replace=False).sum() for _ in range(DRAWS)])
    obs = int(diff[rare].sum())
    return dict(n=len(y), prompts=len(set(q)), strata=strata, sensitivity=sensitivity,
                correct={k: int(a.sum()) for k, a in hit.items()}, pairs=pairs,
                interaction=interaction(boot, diff, hand),
                randomized=dict(n=DRAWS, switched=n, observed=obs, ge=int((random >= obs).sum()),
                                mean=float(random.mean()), p95=float(np.percentile(random, 95))))


def check(result):
    return all(v["ci_pp"] and v["ci_pp"][0] > 0 for v in
               (result["pairs"]["R_A"], result["pairs"]["R_B"], result["interaction"]))


def run(archive, source, folder, out):
    rows, mask = plan(source, archive)
    seal = load(folder/"seal.json")
    require(seal["sources"] == provenance() and set(seal["files"]) == {k+".npz" for k in MODELS},
            "identity")
    verify(folder, seal["files"])
    verify(DATA, {"manifest.json": load(source/"plan/seal.json")["manifest"]})
    verify(DATA, {"train_gold.jsonl": load(DATA/"manifest.json")["outputs"]["train_gold.jsonl"]})
    gold = {r["id"]: r["answer"] for r in read(DATA/"train_gold.jsonl")}
    y = np.array([{"A": -1, "B": 1}[gold[t["id"]]] for t in rows])
    q = np.array([t["question"] for t in rows])
    side = np.array([bool(SIDE.search(t)) for t in q])
    cohorts = dict(common=mask, extra=~mask, full=np.ones(len(mask), bool))
    arms = {}
    for k in MODELS:
        with np.load(folder/(k+".npz"), allow_pickle=False) as data:
            pred = dict(data)
        arms[k] = {n: evaluate(pred, s, n, q[s], y[s]) for n, s in cohorts.items()}
        print(k, "common", arms[k]["common"]["correct"], "full", arms[k]["full"]["correct"])
    decision = {k: bool(check(v["common"])) for k, v in arms.items()}
    dump(out, dict(models=arms, inputs=seal["models"], seed=SEED, draws=DRAWS, criteria=decision,
                   passed=all(decision.values()), protocol=seal["sources"]["protocol"],
                   side_words={k: int(side[s].sum()) for k, s in cohorts.items()},
                   scripts={p: digest(Path(__file__).with_name(p+".py"))
                            for p in ("mq27_views", "mq27_compare", "mq16_score")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "source", "folder", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
