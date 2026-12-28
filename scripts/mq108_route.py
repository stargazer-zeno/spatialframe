"""Cost-matched offline tool routing for the passed MQ108 training diagnostic.

python -B scripts/mq108_route.py RUN RESULTS_PIN MQ106 MQ88 MQ105 NEW
Uses the sealed flags only. No refitting and no new inference.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import load
from mq77_policy import require
from mq89_stats import compare
from mq106_inputs import SEED
import mq108_score as scoring


def random_reference(y0, y1, ii, size, k, reps=10000):
    """Exact mean for K calls sampled without replacement, plus Monte Carlo spread.

    ii is a pair-by-two index into the eligible set. Index size marks a fixed result.
    """
    require(y0.shape == y1.shape == ii.shape and ii.shape[1] == 2, "pair shapes")
    require(0 <= k <= size and np.all(y0[ii == size] == y1[ii == size])
            and sorted(ii[ii != size]) == list(range(size)), "sampling frame")
    a, b = y0.astype(float), y1.astype(float)-y0.astype(float)
    p = k/size if size else 0.
    joint = k*(k-1)/(size*(size-1)) if size > 1 else 0.
    expected = (a[:, 0]*a[:, 1]+p*(a[:, 0]*b[:, 1]+b[:, 0]*a[:, 1])+joint*b[:, 0]*b[:, 1]).sum()
    rng = np.random.default_rng(SEED)
    draws = []
    flags = np.zeros(size+1, bool)
    for _ in range(reps):
        flags.fill(False)
        flags[rng.choice(size, size=k, replace=False)] = True
        draws.append(int(np.where(flags[ii], y1, y0).all(axis=1).sum()))
    return dict(exact=float(expected), simulations=reps, average=float(np.mean(draws)),
                interval=np.percentile(draws, [2.5, 97.5]).tolist())


def run(folder, pin, previous, registry, pairing, out):
    result = load(folder/"results.json", pin)
    require(result["code"] == digest(Path(scoring.__file__)) and result["passed"]
            and result["metrics"]["joint"]["pairs"]["changes"]["local_S-same_S"]["net"] > 0, "gate")
    rows, pairs, plans, info, _, meta = scoring.context(folder, result["seal"], previous, registry, pairing)
    pool = [q for q in info if info[q]["route"]["eligible"]]
    k = sum(r["route"]["ask"] for r in info.values())
    require(k == sum(r["route"]["low"] for r in info.values()), "cost")
    index = {q: i for i, q in enumerate(pool)}
    slots = np.array([[index.get(q, len(pool)) for q in pair] for pair in pairs])
    metrics = {}
    for shape in ("S", "V"):
        choices = {}
        for q, values in plans["joint"].items():
            route = info[q]["route"] if q in info else dict(ask=False, low=False)
            base, full = values["local_B"], values["local_"+shape]
            choices[q] = dict(B=base, full=full, ask=full if route["ask"] else base,
                              low=full if route["low"] else base)

        def success(name):
            return np.array([[choices[i, j][name] == rows[i]["gold"][j] for i, j in pair] for pair in pairs])

        y0, y1 = success("B"), success("full")
        random = random_reference(y0, y1, slots, len(pool), k)
        tests = (("ask", "B"), ("ask", "full"), ("ask", "low"))
        both = compare(rows, choices, pairs, tests, boot=True)
        single = compare(rows, choices, [(q,) for g in pairs for q in g], tests)
        counts = both["hits"]
        expected = result["metrics"]["joint"]["pairs"]["hits"]
        require(counts["full"] == expected["local_"+shape] and counts["B"] == expected["local_B"],
                "base replay")
        passed = counts["ask"] > max(counts["B"], counts["low"], random["exact"])
        metrics[shape] = dict(pairs=both, queries=single, random=random, beats_controls=bool(passed),
                              oracle=int((y0 | y1).all(axis=1).sum()))
        print(shape, len(pool), k, counts, single["hits"], random, passed)
    dump(out, dict(source=pin, plan=meta["routing"], code=digest(Path(__file__)), seed=SEED,
                   eligible=len(pool), calls=k, metrics=metrics))
    print(out.resolve())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("pin")
    cli.add_argument("paths", nargs=4, type=Path)
    opts = cli.parse_args()
    run(opts.folder, opts.pin, *opts.paths)
