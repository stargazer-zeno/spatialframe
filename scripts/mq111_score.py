"""Evaluate sealed occlusion probes on the full HICO training transfer group.

python -B scripts/mq111_score.py MQ90 MQ110 RUN PREDICTION_PIN NEW_JSON
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq23_join import iou
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_auto import LABELS
from mq90_score import LOCKED, SEED, paired
from mq106_inputs import DINO
from mq111_queue import BLIND
from mq111_capture import TRIAL
import mq111_decode as decoder


def effect(values, names):
    x = np.asarray(values, float)
    require(len(x) == len(names) and np.isfinite(x).all(), "measure")
    if not len(x):
        return dict(n=0)
    labels, group, n = np.unique(names, return_inverse=True, return_counts=True)
    sums = np.bincount(group.reshape(-1), weights=x)
    stats = dict(n=len(x), groups=len(labels), mean=round(float(x.mean()), 5),
                 median=round(float(np.median(x)), 5), positive=int((x > 1e-12).sum()),
                 negative=int((x < -1e-12).sum()), macro=round(float((sums/n).mean()), 5))
    if len(labels) > 1:
        draws = np.random.default_rng(SEED).integers(len(labels), size=(10000, len(labels)))
        means = sums[draws].sum(1)/n[draws].sum(1)
        stats["interval"] = np.percentile(means, [2.5, 97.5]).round(5).tolist()
        stats["min_delete"] = round(float(((x.sum()-sums)/(len(x)-n)).min()), 5)
    return stats


def mechanism(rows, valid, names, y, hit):
    idx = np.array([r["i"]-112 for r in valid])
    require(len(idx) == len(rows) == 76 and len(set(idx)) == 76, "paired set")
    raw = np.array([[r["margins"][a] for a in "BTC"] for r in rows])
    b, t, c = raw.T
    d = (c-t)*y[idx]
    targets = np.array(names)[idx]
    tight = np.array([r["drift"] for r in valid])
    tight = tight <= np.median(tight)
    vote = np.array([r["vote"] for r in valid])
    scopes = dict(hit=hit[idx], miss=~hit[idx], lower_drift=tight, higher_drift=~tight,
                  baseline_right=b*y[idx] > 0, baseline_wrong=b*y[idx] <= 0)
    return dict(main=effect(d, targets), geometry=effect(vote*(c-t), targets),
                target=effect((b-t)*y[idx], targets), placebo=effect((b-c)*y[idx], targets),
                groups={k: effect(d[v], targets[v]) for k, v in scopes.items()})


def compare(prediction, base, y, names, hit):
    a = paired(prediction, base, y, names)
    b = paired(hit & (prediction == y), hit & (base == y), np.ones(len(y)), names)
    return dict(side=a, joint=b)


def score(prev, frozen, root, pin, out):
    meta = seal(root/"blind", pin)
    require(meta["code"] == digest(Path(decoder.__file__)) and meta["trial"] == digest(TRIAL), "decoder")
    seal(root/"paired", meta["inputs"])
    seal(prev/"locked", LOCKED)
    seal(prev/"replay", DINO)
    seal(frozen/"blind", BLIND)
    old, proof, det, gold, selected = [load(f, check)[112:354] for f, check in [
        (prev/"locked/decisions.json", None), (prev/"locked/evidence.json", None),
        (prev/"replay/decisions.json", None), (prev/"corrected/labels.json", LABELS),
        (frozen/"blind/choices.json", None)]]
    valid = [r for r in load(root/"paired/paired.json") if r["status"] == "paired" and 112 <= r["i"] < 354]
    y = np.array([r["y"] for r in gold])
    names = [r["name"] for r in old]
    hits, wrist = [], []
    for i, (r, v, d, c) in enumerate(zip(old, proof, det, selected, strict=True)):
        require(r["i"] == i and r["panel"] == "transfer" and
                r["sha"] == v["sha"] == d["sha"] == c["sha"], "transfer order")
        rank = c["picks"]["pose"]["P"]
        hits.append(rank is not None and iou(d["boxes"][rank], v["obj"]) >= .5)
        wrist.append(c["votes"]["wrist"][rank] if c["enabled"] else 0)
    hit = np.array(hits)
    require(len(y) == 242 and len(set(names)) == 25 and int(hit.sum()) == 184, "historical denominator")
    models = {}
    for m, expected in zip(MODELS, (195, 189), strict=True):
        data = load(root/"blind"/(m+".json"))
        require(data["changes"] == 0, "original decisions drifted")
        base = np.array([r[m]["N"] for r in old])
        require((base == y).sum() == expected, "neutral baseline")
        direct = np.array([r[m]["L"] for r in old])
        options = {k: base.copy() for k in data["rows"][0]["votes"]}
        for row, r in zip(data["rows"], valid, strict=True):
            j = row["i"]-112
            require(r["i"] == row["i"] and r["sha"] == old[j]["sha"] and
                    r["vote"] == wrist[j] and row["votes"]["B"] == base[j], "baseline alignment")
            for k, a in options.items():
                a[j] = row["votes"][k]
        options.update(L=direct, wrist=np.where(wrist, wrist, direct))
        report = {k: compare(a, base, y, names, hit) for k, a in options.items()}
        models[m] = dict(effects=mechanism(data["rows"], valid, names, y, hit),
                         counts=report, **{k: data[k] for k in ("stats", "seconds", "tokens", "drift", "changes")})
        print(m, models[m]["effects"]["main"])
        print({k: [u["side"][a] for a in ("candidate", "gain", "harm")]+[u["joint"]["candidate"]]
               for k, u in report.items()})
    dump(out, dict(n=len(y), usable=len(valid), hits=sum(hits), groups=len(set(names)), seed=SEED,
                   pins=dict(decisions=pin, **meta, labels=LABELS, scoring=digest(Path(__file__))),
                   models=models))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "prev frozen root pin out".split():
        parser.add_argument(name, type=str if name == "pin" else Path)
    score(*vars(parser.parse_args()).values())
