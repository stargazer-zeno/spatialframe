"""Shared MQ21 reading and geometry checks for mq21_fit and mq21_score.

Only join anonymous MQ17 training hand rows to MQ16 by exact image identity.
No pose-side field, pseudo-target, other camera or answer selects a hand.
"""
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import checked, digest
from mq16_features import prompt
from mq16_fit import load, require
from mq17_data import separate, inside
from mq17_score import archive


def geometry(rows):
    counts = Counter()
    for row in rows:
        p, mask = row["points"], row["masks"]
        real = [mask[f"hand{i}"] for i in (0,1)]
        ref = [mask[f"hand_ref{i}"] for i in (0,1)]
        size = real[0][2]
        require(size > 0 and all(b[2]==size for b in real+ref), "unequal mask area")
        require(p[0][0] < p[1][0] and separate(*real), "ambiguous candidate ordering")
        require(all(inside(p[i],real[i]) and not inside(p[1-i],real[i]) for i in (0,1)),
                "ambiguous hand center")
        require(all(separate(r,s) for r in real for s in ref), "reference overlaps hand")
        shifts = [sum((a[j]-b[j])**2 for j in (0,1)) for a,b in zip(real,ref)]
        counts["arm_first"] += int("arm0" in mask)
        counts["reference_reversal"] += int(ref[0][0] > ref[1][0])
        counts["reference_overlap"] += int(not separate(*ref))
        counts["unequal_distance"] += int(shifts[0]!=shifts[1])
        counts["vertical_dominant"] += int(abs(p[1][1]-p[0][1]) > p[1][0]-p[0][0])
    return dict(counts)


def align(d, rows, index, folds):
    plan = load(d/"plan/seal.json")
    previous = load(Path("reports/mq17_identity/primary.json"))
    require(plan == previous["plan"], "not the audited MQ17 plan")
    all_items = checked(d/"plan","items.jsonl","seal.json")
    items = all_items[:184]
    lookup = {q["sha"]:i for i,q in enumerate(rows)}
    ids = np.array([lookup[r["sha"]] for r in items])
    require(len(set(ids)) == len(items) == 184, "image coverage")
    require(len({index[i]["group"] for i in ids})==184, "unexpected source overlap")
    for i,r in zip(ids,items):
        require(r["group"]=="mirror" and index[i]["part"]=="hand"
                and r["text"]==[prompt(rows[i],k) for k in ("native","swap")], "input mismatch")
    arm = np.array(["arm0" in row["masks"] for row in items])
    require(arm.sum()==125, "batch split")
    info = dict(n=len(ids), prompts=len({rows[i]["question"] for i in ids}),
                folds=np.bincount(folds[ids]).tolist(), geometry=geometry(items),
                seal=digest(d/"plan/seal.json"))
    return all_items, ids, arm, info


def hand_views(d,model,items):
    keys, _, state, meta = archive(d,model,items)
    previous = load(Path("reports/mq17_identity/primary.json"))["models"][model]
    require(meta == previous["archive"], "different mask archive")
    positions = {tuple(row):i for i,row in enumerate(keys)}
    def take(mask):
        ids = [[positions[i,mask,j] for j in (0,1)] for i in range(184)]
        return state[np.asarray(ids),-1].astype(float)

    original = take("original")
    real = (take("hand0")+take("hand1"))/2
    neighbor = (take("hand_ref0")+take("hand_ref1"))/2
    return np.stack([original,real,neighbor],axis=1)
