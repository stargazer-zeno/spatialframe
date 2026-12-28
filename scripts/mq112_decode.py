"""Rebuild all rendered views and seal the MQ112 decisions before reading answers.

python -B scripts/mq112_decode.py MQ84_DATA MQ84_CAP MQ87 MQ87_CAP RUN VIEW_PIN Q4_PIN Q8_PIN NEW
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq77_inputs import seal, load, MODELS
from mq77_policy import require
from mq84_capture import DATA
from mq90_inputs import CROSS
from mq111_decode import margin, decision, LEGACY
import mq112_capture as cap


def history(prior, first, last, crossed, model):
    seal(prior, DATA)
    pilot = load(prior/"views.json")[:4]
    seal(first/model, LEGACY[model])
    old = read(first/model/"pilot.jsonl")
    original = {}
    for v, r in zip(pilot, old, strict=True):
        require(v["i"] == r["i"] and v["panel"] == r["panel"] == "source", "pilot")
        original[r["i"]] = (v["stamps"]["N"], r["arms"]["N"]["scores"])
    seal(last/"blind", CROSS)
    pin = load(last/"blind/cost.json")[model]["seal"]
    seal(crossed/model, pin)
    for r in read(crossed/model/"scores.jsonl"):
        if "N" in r["arms"]:
            original[r["i"]+354] = (r["stamps"]["N"], r["arms"]["N"]["scores"])
    require(len(original) == 60, "control count")
    return original


def decode(prior, first, last, crossed, root, views, q4, q8, out):
    folder = root/"views"
    info = seal(folder, views)
    table = load(folder/"views.json")
    received, controls, summaries = {}, {}, {}
    raw = dict(q4=q4, q8=q8)
    for key in MODELS:
        controls[key] = history(prior, first, last, crossed, key)
        p = root/(key+"_raw")
        meta = seal(p, raw[key])
        require(meta["key"] == key and meta["views"] == views and meta["plan"] == info["protocol"] and
                meta["code"] == digest(Path(cap.__file__)), "input version")
        received[key] = read(p/"scores.jsonl")
        require(len(received[key]) == len(table) == 140 and
                load(p/"repeat.json")["scores"] == received[key][0]["values"]["B"]["scores"], "repeat")
        summaries[key] = dict(rows=[], elapsed=Counter(), tokens=Counter(), stats=meta["stats"],
                              max_drift=0., exact=0, compared=0)
    for j, ((idx, images), row) in enumerate(zip(cap.inputs(folder, views), table, strict=True)):
        stamps = {k: cap.stamp(v) for k, v in images.items()}
        for key in MODELS:
            rec, summary = received[key][j], summaries[key]
            require(idx == rec["i"] == row["i"] and
                    tuple(rec["values"]) == cap.rotate(j, "moves" in row), "input order")
            values = {}
            for k, v in rec["values"].items():
                require(stamps[k] == v["stamps"] and v["seconds"] > 0 and
                        v["free"] >= cap.RESERVE and v["tokens"] == rec["values"]["B"]["tokens"],
                        "image, text or budget")
                summary["elapsed"][k] += v["seconds"]
                summary["tokens"][k] += sum(v["tokens"])
                values[k] = margin(v["scores"], row["h"])
            if idx in controls[key]:
                expected, scores = controls[key].pop(idx)
                prior_value = margin(scores, row["h"])
                require(expected == stamps["B"] and decision(prior_value) == decision(values["B"]),
                        "original drift")
                summary["max_drift"] = max(summary["max_drift"], abs(prior_value-values["B"]))
                summary["compared"] += 1
                summary["exact"] += int(np.array_equal(scores, rec["values"]["B"]["scores"]))
            votes = {k: decision(v) for k, v in values.items()}
            summary["rows"].append(dict(i=idx, sha=row["im"]["sha"], votes=votes, margins=values))
    out.mkdir()
    for key, report in summaries.items():
        require(not controls[key] and report["compared"] == 60, "missing originals")
        dump(out/(key+".json"), report)
        print(key, report["stats"], "control", report["exact"], report["max_drift"], report["tokens"])
    dump(out/"seal.json", dict(raw=raw, inputs=views, protocol=info["protocol"], legacy=LEGACY,
         crossed=CROSS, code=digest(Path(__file__)), files={p.name: digest(p) for p in out.iterdir()}))
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in "prior first last crossed root views q4 q8 out".split():
        cli.add_argument(name, type=str if name in ("views", "q4", "q8") else Path)
    decode(*vars(cli.parse_args()).values())
