"""Score frozen MQ119 votes, grouped random controls and target diagnostics.

python -B scripts/mq119_score.py MQ90 RUN PIN NEW_JSON
Uses corrected training answers only after validating both blind seals.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq23_join import iou
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_score import paired, counts, SEED
from mq118_score import truth, statistics, assignment, indicators, FIELDS
from mq119_select import PANELS, PLAN
import mq119_decode as decoder

COMPARISONS = ("G-S", "R-S", "B-S", "F-S", "L-S", "T-S", "C-S",
               "G-F", "R-L", "R-C", "B-T", "B-R")
STRATA = ("eligible", "noun", "tier", "single")


def frozen(run, pin):
    meta = seal(run/"blind", pin)
    require(meta["plan"] == digest(PLAN) and meta["code"] == digest(Path(decoder.__file__)), "seal")
    selected = seal(run/"selected", meta["selected"])
    require(selected["plan"] == meta["plan"], "protocol")
    return array(run/"blind/votes.npz"), load(run/"selected/rows.json")


def target(r, ref):
    require(r["wrists"] == ref["wrists"] and r["sha"] == ref["sha"], "pose match")
    if ref["obj"] is None:
        return "unknown"
    matches = [iou(b, ref["obj"]) >= .5 for b in r["boxes"]]
    if r["top"] is not None and matches[r["top"]]:
        return "top"
    return "alternative" if any(matches) else "miss"


def opportunity(d, y, ids):
    s = d["S"][ids, 0]
    require((s == d["S"][ids, 1]).all() and d["single"][ids].all(), "side parity")
    wrong = int((s != y[ids]).sum())
    return dict(n=len(s), nouns=len(set(d["name"][ids])), errors=wrong, flip_net=2*wrong-len(s),
                direct={m: counts(d["D"][ids, j], s, y[ids]) for j, m in enumerate(MODELS)})


def breakdown(d, y, boxes, ids):
    return dict(total=opportunity(d, y, ids), target={
        k: opportunity(d, y, ids & (boxes == k)) for k in sorted(set(boxes[ids]))})


def groups(d, mask, chosen, kind):
    pool = mask & d["single" if kind == "single" else "eligible"]
    require(not (chosen & ~pool).any(), "assignment pool")
    strata = {}
    for i in np.flatnonzero(pool):
        attr = d["name"][i] if kind == "noun" else (d["tier"][i] if kind == "tier" else 0)
        strata.setdefault((d["panel"][i], attr), []).append(i)
    return [(np.array(g), int(chosen[g].sum())) for g in strata.values()]


def control(d, y, mask, arm):
    chosen = mask & d["conflict" if arm == "G" else "review"]
    change = indicators(d["D"] if arm == "R" else -d["S"], y) - indicators(d["S"], y)
    wrong = (d["S"][:, 0] != y).astype(int)
    require(np.array_equal(d[arm][chosen], (d["D"] if arm == "R" else -d["S"])[chosen])
            and np.array_equal(d[arm][~chosen & mask], d["S"][~chosen & mask]), "assignment")
    result = {}
    for kind in STRATA:
        by = groups(d, mask, chosen, kind)
        result[kind] = dict(allocatable=sum(k for g, k in by if 0 < k < len(g)),
                            errors=assignment(wrong, by, chosen),
                            **{k: assignment(change[:, j], by, chosen) for j, k in enumerate(FIELDS)})
    return result


def panel(d, y, boxes, mask):
    single = mask & d["single"]
    sides = dict(single=single, eligible=mask & d["eligible"], unavailable=single & ~d["eligible"],
                 agree=mask & (d["kind"] == "agree"), conflict=mask & d["conflict"],
                 review=mask & d["review"], low=mask & d["low"], wide=mask & d["wide"],
                 unreviewed=mask & d["conflict"] & ~d["review"])
    return dict(n=int(mask.sum()), nouns=len(set(d["name"][mask])),
                outcomes={a: statistics(d[a][mask], y[mask]) for a in decoder.ARMS},
                paired={ab: {m: paired(d[ab[0]][mask, j], d[ab[2]][mask, j], y[mask], d["name"][mask])
                             for j, m in enumerate(MODELS)} for ab in COMPARISONS},
                sides={k: breakdown(d, y, boxes, ids) for k, ids in sides.items()},
                random={k: control(d, y, mask, k) for k in ("G", "B", "R")})


def main(root, run, pin, out):
    d, rows = frozen(run, pin)
    y = truth(root, d, rows)
    refs = load(root/"locked/evidence.json")
    boxes = np.array([target(r, p) for r, p in zip(rows, refs, strict=True)])
    result = {p: panel(d, y, boxes, d["panel"] == p) for p in PANELS}
    result["all"] = panel(d, y, boxes, np.ones(len(y), bool))
    dump(out, dict(blind=pin, seed=SEED, bootstrap=10000, evidence_verified=False, panels=result))
    print(result["all"]["outcomes"], digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "root run pin out".split():
        parser.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(parser.parse_args()))
