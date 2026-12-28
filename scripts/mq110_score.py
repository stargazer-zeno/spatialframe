"""Evaluate sealed HICO training choices with fixed targets and HAKE proxies.

python -B scripts/mq110_score.py MQ90 BLIND PIN NEW_JSON
All counts use full panels. Each joint event must come from one selected box.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq23_join import iou
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_auto import verify, LABELS
from mq90_score import paired, SIZES, LOCKED, SEED, HIST
from mq110_select import detector, DINO, MODES, SOURCES

FIELDS = ("object", "side", "joint")


def event(hit, correct):
    return int(hit), int(correct), int(hit and correct)


def outcomes(boxes, votes, target, fallback, truth):
    """No target overlap credit for missing detections. A null vote keeps L."""
    require(len(votes) in (0, len(boxes)) and truth in (-1, 1), "route")
    if not boxes:
        return [event(False, fallback == truth)]
    return [event(iou(b, target) >= .5, ((votes[j] if votes else 0) or fallback) == truth)
            for j, b in enumerate(boxes)]


def transition(a, b):
    # Object and hand correctness in chronological order, e.g. 01>11.
    return "".join(map(str, a[:2]))+">"+"".join(map(str, b[:2]))


def one_panel(rows, model, reader):
    names = [r["name"] for r, *_ in rows]
    values = [outcomes(z["boxes"], c["votes"][reader], v["obj"], r[model]["L"], y)
              for r, z, v, c, y in rows]
    base = np.array([x[0] for x in values])
    upper, results = {}, {}
    for s in ("any", *SOURCES):
        maximum = [np.max(x, axis=0) if c["enabled"] and (s == "any" or c["regions"][s]) else x[0]
                   for x, (_, _, _, c, _) in zip(values, rows, strict=True)]
        upper[s] = np.sum(maximum, axis=0).tolist()
    for s in SOURCES:
        table = {}
        for k in MODES:
            picks = [c["picks"][s][k] or 0 for _, _, _, c, _ in rows]
            selected = np.array([x[j] for x, j in zip(values, picks, strict=True)])
            changed = Counter(transition(a, b) for a, b, j in zip(base, selected, picks, strict=True) if j)
            win = (selected > base).sum(0).tolist()
            harm = (selected < base).sum(0).tolist()
            table[k] = dict(count=selected.sum(0).tolist(), gain=win, harm=harm, changed=sum(changed.values()))
            if k == "P":
                table[k]["transitions"] = dict(changed)
                table[k]["paired"] = {f: paired(selected[:, i], base[:, i], np.ones(len(base)), names)
                                      for i, f in enumerate(FIELDS)}
        results[s] = table
    return dict(upper=upper, **results)


def panel(rows, tag):
    n = len(rows)
    groups = len({r["name"] for r, *_ in rows})
    require((n, groups) == SIZES[tag], "panel shape")
    enabled = [c for _, _, _, c, _ in rows if c["enabled"]]
    cover = {}
    for s in SOURCES:
        eligible = [c for c in enabled if c["regions"][s]]
        cover[s] = dict(available=len(eligible), multiple=sum(len(c["scores"]) > 1 for c in eligible),
                        split=sum(len(set(c["votes"]["wrist"])) > 1 for c in eligible))
    results = {}
    for m, past in zip(MODELS, HIST[tag], strict=True):
        old = {key: sum(r[m][key] == y for r, _, _, _, y in rows) for key in rows[0][0][m]}
        require(tuple(old[k] for k in "DLNE" if k in old) == past, "historical references")
        old["person"] = sum((z["P"] or r[m]["L"]) == y for r, z, _, _, y in rows)
        results[m] = dict(controls=old, **{a: one_panel(rows, m, a) for a in ("wrist", "tips")})
    return dict(n=n, groups=groups, routed=len(enabled), coverage=cover, **results)


def score(prev, blind, pin, out):
    seal(prev/"locked", LOCKED)
    seal(prev/"replay", DINO)
    info = seal(blind, pin)
    require(info["protocol"] == digest(detector.PLAN) and info["replay"] == DINO and
            info["selector"] == digest(Path(__file__).with_name("mq110_select.py")), "protocol")
    by_group = {tag: [] for tag in SIZES}
    for r, z, v, c, t in zip(load(prev/"locked/decisions.json"), load(prev/"replay/decisions.json"),
                             load(prev/"locked/evidence.json"), load(blind/"choices.json"),
                             load(prev/"corrected/labels.json", LABELS), strict=True):
        verify(v, r, z)
        require(r["sha"] == c["sha"] and r["linked"] and v["obj"] is not None and
                r["i"] == len(by_group[r["panel"]]) and c["votes"]["wrist"] == z["votes"],
                "alignment")
        by_group[r["panel"]].append((r, z, v, c, t["y"]))
    tables = {tag: panel(rows, tag) for tag, rows in by_group.items()}
    for tag, stats in tables.items():
        print(tag, stats["coverage"])
        for m in MODELS:
            for a in ("wrist", "tips"):
                tab = stats[m][a]
                print(m, a, "F / pose P / hand P / upper", tab["pose"]["F"]["count"],
                      tab["pose"]["P"]["count"], tab["hand"]["P"]["count"], tab["upper"]["any"])
    primary = tables["transfer"]
    for m, w, tip in zip(MODELS, (190, 185), (193, 188), strict=True):
        require(primary[m]["wrist"]["pose"]["F"]["count"][1] == w and
                primary[m]["tips"]["pose"]["F"]["count"][1] == tip and
                primary[m]["wrist"]["upper"]["any"][1] == w+5, "old HICO results")
    dump(out, dict(panels=tables, order=FIELDS, seed=SEED, draws=10000,
                   pins=dict(choices=pin, **info, labels=LABELS, locked=LOCKED, scoring=digest(Path(__file__)))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "prev blind pin out".split():
        parser.add_argument(name, type=str if name == "pin" else Path)
    score(*vars(parser.parse_args()).values())
