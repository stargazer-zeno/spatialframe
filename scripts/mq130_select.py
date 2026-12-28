"""Freeze two visibility policies and the census without logits or answers.

python -B scripts/mq130_select.py MQ129 NEW
Private masks feed mq130_replay. Only coverage.json contains public summaries.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require

PLAN = Path(__file__).resolve().parents[1]/"reports/mq130_single/protocol.md"
SELECTED = "1e51d6dd66871e5088d9415390a49cee41dfa1d72fb20030872a9474902bf0ea"
PARTS = ("hand", "foot", "leg")
ARMS = ("R", "X", "C")
same = np.testing.assert_array_equal


def boundary(source):
    """kth observed order statistic. No interpolation or target quantile."""
    k = (len(source)+2)//5
    require(k > 0 and np.all(np.isfinite(source)), "missing calibration data")
    return k, float(np.partition(source, k-1)[k-1])


def select(part, group, q, eligible):
    ix = np.flatnonzero(eligible)
    require(set(part[ix]) == set(PARTS) and (q[ix] >= .5).all(), "single-side support")
    k, _ = boundary(q[ix])
    ranked = np.zeros_like(eligible)
    ranked[ix[np.argsort(q[ix], kind="stable")[:k]]] = True
    cross = np.zeros_like(eligible)
    folds = {}
    for p in PARTS:
        src = eligible & (part != p)
        dst = eligible & (part == p)
        overlap = set(group[src]) & set(group[dst])
        require(not overlap, "source and destination share a group")
        count, cut = boundary(q[src])
        cross[dst] = q[dst] <= cut
        folds[p] = dict(source=int(src.sum()), order=count, threshold=cut,
                        source_at_cut=int(sum(q[src] == cut)), target_at_cut=int(sum(q[dst] == cut)),
                        median=float(np.median(q[dst])), shared_groups=len(overlap))
    masks = dict(R=ranked, X=cross, C=eligible)
    for p in ("all", *PARTS):
        dst = eligible if p == "all" else eligible & (part == p)
        panels = dict(**masks, shared=ranked & cross, only_R=ranked & ~cross,
                      only_X=cross & ~ranked)
        folds.setdefault(p, {}).update(
            counts={k: int(sum(v & dst)) for k, v in panels.items()},
            groups={k: len(set(group[v & dst])) for k, v in masks.items()})
    return masks, folds


def main(prior, out):
    seal(prior/"selected", SELECTED)
    d = array(prior/"selected/selection.npz")
    rows = load(prior/"selected/All/rows.json")
    for k in ("i", "part", "h"):
        same([r[k] for r in rows], d["ids" if k == "i" else k])
    use = d["kind"] == "single"
    require(len(rows) == len(set(d["ids"])) == 609 and len(set(d["group"])) == 484 and
            use.sum() == 83 and (d["h"][use] == 0).all(), "historical panel")
    require(all(rows[n]["kind"] == "direct" and rows[n]["order"] == 1
                for n in np.flatnonzero(use)), "direct support")
    q = np.where(use, -d["scores"], np.nan)
    masks, folds = select(d["part"], d["group"], q, use)
    same(masks["R"], d["chosen"] & use)
    out.mkdir()
    np.savez(out/"masks.npz", **masks, q=q, sha=[r["sha"] for r in rows],
             **{k: d[k] for k in ("ids", "group", "part")})
    dump(out/"coverage.json", folds)
    dump(out/"seal.json", dict(source=SELECTED, code=digest(Path(__file__)), plan=digest(PLAN),
         files={k: digest(out/k) for k in ("masks.npz", "coverage.json")}))
    print(folds["all"], digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=2, type=Path)
    main(*cli.parse_args().paths)
