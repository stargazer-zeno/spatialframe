"""Exact joint palette sensitivity for MQ63, after the primary evaluation.

python -B scripts/mq63_assignment.py BASE MQ61 MQ62 ROOT NEW.json
Both models share one fair palette coin per eligible photograph.
"""
import argparse
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq61_score import array, read
from mq63_score import validate

KEYS = ("q4", "q8")


def joint(l, u, eligible):
    """Integer outcome counts, retaining dependence between models."""
    require(l.shape == u.shape == (len(eligible), 2) and eligible.dtype == bool and
            np.isin(l, [0, 1]).all() and np.isin(u, [0, 1]).all() and
            np.array_equal(l[~eligible], u[~eligible]), "assignment inputs")
    start = tuple(map(int, l[~eligible].sum(0)))
    counts = Counter({start: 1})
    for a, b in zip(l[eligible].tolist(), u[eligible].tolist(), strict=True):
        nxt = Counter()
        for (i, j), count in counts.items():
            nxt[i+a[0], j+a[1]] += count
            nxt[i+b[0], j+b[1]] += count
        counts = nxt
    require(sum(counts.values()) == 2**int(sum(eligible)), "total mass")
    return counts


def alternative(l, u, eligible):
    """Group identical paired differences and convolve binomial polynomials."""
    base = tuple(map(int, u.sum(0)))
    delta = l.astype(int)-u.astype(int)
    groups = Counter(map(tuple, delta[eligible].tolist()))
    masses = {base: 1}
    for (dx, dy), n in groups.items():
        table = Counter()
        for t in range(n+1):
            coefficient = comb(n, t)
            for (a, b), value in masses.items():
                table[a+t*dx, b+t*dy] += coefficient*value
        masses = table
    return masses


def summarize(l, u, eligible, targets):
    mass = joint(l, u, eligible)
    require(mass == alternative(l, u, eligible), "joint coefficients")
    total = sum(mass.values())
    size = int(sum(eligible))
    models = {}
    center = (l.astype(int)+u.astype(int)).sum(0).tolist()
    delta = (l.astype(int)-u.astype(int))
    for i, key in enumerate(KEYS):
        row = Counter()
        for xy, n in mass.items():
            row[xy[i]] += n
        fixed = int(sum((l[:, i] == 1) & (u[:, i] == 1)))
        swing = int(sum(l[:, i] != u[:, i]))
        require(row == {fixed+t: comb(swing, t)*2**(size-swing) for t in range(swing+1)},
                "binomial marginal")
        require(sum(2*x*n for x, n in row.items()) == total*center[i] and
                sum((2*x-center[i])**2*n for x, n in row.items()) == total*swing, "moments")
        def quantile(k):
            cum = 0
            for value in sorted(row):
                cum += row[value]
                if cum*40 >= k*total:
                    return value
            raise ValueError("empty marginal")
        meet = {k: sum(n for x, n in row.items() if x >= bound[i])/total
                for k, bound in targets.items()}
        models[key] = dict(mean=center[i]/2, variance=swing/4, both_right=fixed,
            both_wrong=len(l)-swing-fixed, only_L=int(sum(delta[:, i] == 1)),
            only_U=int(sum(delta[:, i] == -1)), central=[quantile(1), quantile(39)], meet=meet)
    cov4 = sum((2*x-center[0])*(2*y-center[1])*n for (x, y), n in mass.items())
    require(cov4 == total*int(delta[:, 0] @ delta[:, 1]), "paired covariance")
    both = {k: sum(n for (x, y), n in mass.items() if x >= a and y >= b)/total
            for k, (a, b) in targets.items()}
    return dict(coins=size, assignments=str(total), support=len(mass), covariance=cov4/(4*total),
                models=models, joint=both, thresholds=targets)


def run(base, prior, direct, root, out):
    validate(root, direct)
    seal = load(root/"score/seal.json")
    require(seal["predictions"] == digest(root/"predictions/seal.json"), "prediction version")
    verify(root/"score", {"results.json": seal["results"]})
    report = load(root/"score/results.json")["models"]
    _, td, _, y = read(base, prior/"input", prior/"fit")
    eligible = np.zeros(len(y), bool)
    eligible[td["state"] == 3] = [j["reflect"] for j in load(root/"views/jobs.json")]
    sides = [array(root/"predictions"/(k+"_side.npz")) for k in KEYS]
    def answers(name):
        return np.column_stack([s[name] == y for s in sides]).astype(int)
    targets = dict(beat_F=(answers("F").sum(0)+1).tolist(), match_T=answers("T").sum(0).tolist(),
                   reach_M=[report[k]["M"]["mean"] for k in KEYS])
    result = summarize(answers("L"), answers("U"), eligible, targets)
    require(result["coins"] == 180, "eligible count")
    for key in KEYS:
        t = report[key]["counts"]["all"]
        require(result["models"][key]["mean"]*2 == t["L"]["correct"]+t["U"]["correct"], "score mean")
    result["specification"] = digest(Path(__file__).resolve().parents[1]/"reports/mq63_reflect/assignment.md")
    dump(out, result)
    print(out, result["models"], result["joint"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "prior", "direct", "root", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
