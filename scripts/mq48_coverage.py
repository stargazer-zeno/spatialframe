"""Explain full MQ43 changes by paired-candidate availability, without selection.

Usage: python -B scripts/mq48_coverage.py MQ16 MQ8 MQ37_RUN BLIND MQ43_SCORE NEW_JSON
Outputs training aggregates only. A pose order is not a verified identity.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq30_data import plan, labels, LOWER
from mq39_inputs import rows
from mq43_score import read, validate_seal, MODELS


def split_effect(old, new, truth):
    """Attribute gains and losses per version and per question, retaining ties."""
    n = len(truth)
    a, b = old["h"], new["h"]
    require(n and a.shape == b.shape == truth.shape == (n,)
            and np.isin(truth, (-1, 1)).all()
            and np.isin([a, b], (-1, 0, 1)).all(), "invalid labels or order")
    require(np.array_equal(old["H"], new["H"]), "baseline changed")
    for d in (old, new):
        require(d["M"].shape == d["H"].shape == (n, 4)
                and np.isin(d["M"], (-1, 0, 1)).all()
                and np.array_equal(d["M"][d["h"] == 0], d["H"][d["h"] == 0]), "fallback")
    masks = dict(neither=(a == 0) & (b == 0), acquired=(a == 0) & (b != 0),
                 lost=(a != 0) & (b == 0), same=(a != 0) & (a == b),
                 reversed=(a != 0) & (a == -b))
    require(np.all(np.sum(list(masks.values()), axis=0) == 1), "partition")
    x, y = old["M"] == truth[:, None], new["M"] == truth[:, None]
    groups = {}
    for name, mask in masks.items():
        p, q = x[mask], y[mask]
        groups[name] = dict(n=int(mask.sum()),
            changed=int((old["M"][mask] != new["M"][mask]).any(1).sum()),
            gained=(~p & q).sum(0).tolist(), hurt=(p & ~q).sum(0).tolist(),
            mean_delta=float((q.sum()-p.sum())/4),
            all_delta=int(q.all(1).sum()-p.all(1).sum()),
            wrong_to_all=int((~p.any(1) & q.all(1)).sum()),
            all_to_wrong=int((p.all(1) & ~q.any(1)).sum()))
    return groups


def reconcile(groups, effect):
    for k in ("gained", "hurt"):
        require(np.array_equal(np.sum([d[k] for d in groups.values()], axis=0), effect[k]),
                "version totals")
    for field, target in (("wrong_to_all", "wrong_to_all"), ("all_to_wrong", "all_to_none")):
        require(sum(d[field] for d in groups.values()) == effect[target], "transition totals")
    for k in ("mean", "all"):
        net = sum(d[k+"_delta"] for d in groups.values())
        require(net == effect[k]["gains"] - effect[k]["losses"], "net totals")


def run(base, archive, prior, blind, score, out):
    kind = validate_seal(blind)
    ref = load(score)
    require(kind in ("lower", "hand") and ref["kind"] == kind and ref["conditional"]
            and ref["seal"] == digest(blind/"seal.json"), "requires matched full study")
    _, idx, _, parts = plan(base)
    if kind == "lower":
        ids = np.flatnonzero(np.isin(parts, LOWER))
        before, after, targets = "frame", "question", LOWER
    else:
        ids = np.array([r[0] for r in rows(base, archive, prior, "full")])
        before, after, targets = "original", "recover", ("hand",)
    require(len(ids) == (369 if kind == "lower" else 240) and ref["reference"] == before, "cohort")
    data = read(blind, kind, ids)
    truth = labels(idx, targets)[ids]
    result = {}
    for part in ((*LOWER, "lower") if kind == "lower" else ("hand",)):
        mask = parts[ids] == part if part != "lower" else np.ones(len(ids), bool)
        result[part] = {}
        for model in MODELS:
            selected = [{k: data[model][name][k][mask] for k in ("h", "M", "H")}
                        for name in (before, after)]
            groups = split_effect(*selected, truth[mask])
            if kind == "hand":
                require(all(v["changed"] == 0 for k, v in groups.items() if k != "acquired")
                        and not groups["lost"]["n"] and not groups["reversed"]["n"], "recovery")
            reconcile(groups, ref["results"][part][model][after]["versus_reference"])
            result[part][model] = groups
    dump(out, dict(kind=kind, before=before, after=after, subject_verified=False, results=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "archive", "prior", "blind", "score", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
