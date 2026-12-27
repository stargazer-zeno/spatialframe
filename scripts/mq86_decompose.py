"""Describe crossed hand, slot and color margins in sealed MQ86 decisions.

python -B scripts/mq86_decompose.py BLIND SCORES_JSON NEW_JSON
Consumes aggregate counts for verification. Does not change any prediction.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import sign, require


def split(aligned):
    """Each input is oriented to original screen-right by multiplying m by s*c."""
    require(aligned.ndim == 3 and aligned.shape[1:] == (2, 2)
            and np.isfinite(aligned).all() and len(aligned) > 0, "alignment")
    s = np.array([[1, 1], [-1, -1]])
    c = s.T
    m = aligned*s*c
    basis = np.stack([s*c, c, np.ones_like(c), s])
    coeff = np.einsum("nij,kij->nk", m, basis)/4
    np.testing.assert_allclose(np.einsum("nk,kij->nij", coeff, basis), m, atol=1e-11, rtol=0)
    np.testing.assert_allclose((coeff**2).sum(1), (m**2).mean((1, 2)), atol=1e-10)
    return coeff


def summarize(aligned, actual, cell):
    coeff = split(aligned)
    f, s = coeff[:, :2].T
    pred = sign(np.column_stack((f+s, f-s)))
    np.testing.assert_array_equal(pred, actual)
    valid = (pred != 0).all(1)
    switched = np.abs(s) > np.abs(f)
    np.testing.assert_array_equal(switched[valid], (pred[:, 0] != pred[:, 1])[valid])
    require(sum(valid & switched) == cell["slot"] and sum(~valid) == cell["tie"]
            and sum(valid & ~switched) == cell["both"]+cell["wrong"], "partition")
    energy = coeff**2
    total = energy.sum(1)
    use = total > 0
    return dict(n=len(f), zero=int(sum(~use)), slot_dominates=int(sum(switched & valid)),
                mean_abs=dict(zip("FSKI", np.abs(coeff).mean(0).tolist())),
                share=(dict(zip("FSKI", (energy[use]/total[use, None]).mean(0).tolist()))
                       if use.any() else None))


def run(blind, scores, out):
    results = load(scores)
    seal(blind, results["predictions"])
    analysis = {}
    for name, panel in results["panels"].items():
        for key, d in panel.items():
            z = array(blind/f"{name}_{key}.npz")
            row = {arm: summarize(z[arm+"_raw"], z[arm+"_separate"], d["orders"]["pairs"][arm])
                   for arm in ("G", "C")}
            analysis[name+"_"+key] = row
            print(name, key, row)
    dump(out, dict(panels=analysis, results=digest(scores)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs=3)
    run(*p.parse_args().paths)
