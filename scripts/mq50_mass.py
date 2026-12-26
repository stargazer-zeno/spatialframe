"""Post-hoc audit of per-example training mass for MQ50.

python -B scripts/mq50_mass.py MQ16 FIT NEW_JSON. Training archive only.
No predictions or thresholds are changed.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump
from mq16_fit import load, require
from mq50_fit import plan, LOWER, labels
from mq50_loss import counts, relation_links
from mq50_score import validate


def concentration(n, links):
    require(n > 0, "empty fold")
    mass = np.full(n, .5/n)
    active = np.zeros(n, bool)
    for k in ("change", "preserve"):
        e = links[k]
        if not len(e):
            mass += .25/n
            continue
        prompts = np.unique(e[:, 2])
        for q in prompts:
            rows = e[e[:, 2] == q, :2].ravel()
            require(np.min(rows) >= 0 and np.max(rows) < n, "endpoint")
            active[rows] = True
            np.add.at(mass, rows, .25/(len(prompts)*len(rows)))
    require(abs(mass.sum()-1) < 1e-10, "mass balance")
    return dict(n=n, endpoints=int(active.sum()), endpoint_mass=float(mass[active].sum()),
                max_relative=float(n*mass.max()), inverse_sum_sq=float(1/(mass@mass)))


def run(base, fit, out):
    validate(fit)
    rows, idx, folds, _ = plan(base)
    with np.load(fit/"joint_q4.npz") as p, np.load(fit/"joint_q8.npz") as q:
        ids, h = p["ids"], p["h"]
        require(np.array_equal(h, q["h"]) and np.array_equal(ids, q["ids"]), "cohort")
    gold = labels(idx, ("hand",))+labels(idx, LOWER)
    result = {}
    for f in [0, 1, 2, 3, None]:
        tr = h != 0
        if f is not None:
            tr &= folds[ids] != f
        use = ids[tr]
        text, photo, src = (np.array([ref[i][key] for i in use]) for ref, key in
                            [(rows, "question"), (rows, "sha"), (idx, "group")])
        links = relation_links(text, photo, src, gold[use]*h[tr], h[tr])
        if f is not None:
            for model in ("q4", "q8"):
                saved = load(fit/("joint_"+model+".json"))[f]
                require(saved["groups"] == counts(links) and saved["n_train"] == len(use), "fold")
        result["all" if f is None else "fold"+str(f)] = concentration(len(use), links)
    dump(out, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "fit", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
