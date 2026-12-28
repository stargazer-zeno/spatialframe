"""Audit feasibility only after sealing all translation masks.

python -B scripts/mq111_room.py MQ90 PAIRED PIN NEW_JSON
The aggregate gate never assigns or removes individual interventions.
"""
from collections import Counter
from pathlib import Path
import argparse

import numpy as np
from mq8_data import digest, dump
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_auto import LABELS
from mq90_score import LOCKED, SIZES
from mq111_geometry import pairs


def stats(x):
    if not x:
        return None
    return np.percentile(x, [0, 25, 50, 75, 100]).round(5).tolist()


def summarize(rows, records, n):
    selected = [r for r in rows if r["status"] == "paired"]
    usable = [r for r in rows if r["status"] != "hands"]
    result = dict(n=n, routed=len(rows), reasons=dict(Counter(r["status"] for r in rows)),
                  paired=len(selected), groups=len({r["name"] for r in selected}),
                  hand_overlap=sum(r["hand"] > 0 for r in usable), reliable=len(usable),
                  no_overlap=sum(r["hand"] == 0 for r in selected),
                  area=stats([r["retained"] for r in selected]),
                  fraction=stats([r["retained"]/r["inside"] for r in selected]),
                  shift=stats([r["shift"] for r in selected]), drift=stats([r["drift"] for r in selected]))
    result["room"] = {}
    for m in MODELS:
        aligned = [records[t["i"]] for t in selected]
        out = {}
        for tag in ("L", "N"):
            if aligned and all(tag in r[m] for r, _ in aligned):
                wrong = [r["name"] for r, y in aligned if r[m][tag] != y]
                out[tag] = dict(misses=len(wrong), nouns=len(set(wrong)))
        result["room"][m] = out
    return result


def audit(prev, paired, pin, out):
    masks = list(pairs(paired, pin))
    table = load(paired/"paired.json")
    require(len(masks) == sum(r["status"] == "paired" for r in table), "count")
    seal(prev/"locked", LOCKED)
    labels = load(prev/"corrected/labels.json", LABELS)
    old = load(prev/"locked/decisions.json")
    records = [(r, t["y"]) for r, t in zip(old, labels, strict=True)]
    require(all(old[r["i"]]["sha"] == r["sha"] and old[r["i"]]["name"] == r["name"]
                for r in table), "association")
    panels = {k: summarize([r for r in table if old[r["i"]]["panel"] == k], records, n)
              for k, (n, _) in SIZES.items()}
    x = panels["transfer"]
    allow = x["groups"] >= 2 and all(x["room"][m]["N"]["misses"] > 0 for m in MODELS)
    dump(out, dict(code=digest(Path(__file__)), paired=pin, allow=allow, panels=panels))
    print(x, "allow", allow)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in "prev paired pin out".split():
        cli.add_argument(name, type=str if name == "pin" else Path)
    audit(*vars(cli.parse_args()).values())
