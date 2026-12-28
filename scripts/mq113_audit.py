"""Recount arms directly from raw logits with a second arithmetic path.

python -B scripts/mq113_audit.py MQ16 MQ101 RUN BLIND_PIN RESULTS OUT
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, read, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq105_prepare import SOURCES
from mq111_audit import score
from mq113_score import truth


def verify(source, old, root, pin, results, out):
    info = seal(root/"blind", pin)
    seal(root/"views", info["views"])
    seal(old/"blind", SOURCES["body"])
    data = array(root/"blind/predictions.npz")
    original = array(old/"blind/body.npz")
    idx = {i: j for j, i in enumerate(original["ids"])}
    y = truth(source, data)
    rows = load(root/"views/views.json")
    output = load(results)
    report = {}
    for key in ("q4", "q8"):
        path = root/(key+"_raw")
        stats = seal(path, info["raw"][key])["stats"]
        scores = {x["i"]: x["values"] for x in read(path/"scores.jsonl")}
        require(len(scores) == 251 and stats["inputs"] == 6*len(scores), "records")
        total = dict.fromkeys("DLFEO", 0)
        flips = dict.fromkeys(("help", "hurt"), 0)
        for t, (i, r, a) in enumerate(zip(data["ids"], rows, y, strict=True)):
            require(i == r["i"] and a in (-1, 1), "alignment")
            j = idx[i]
            h = original["h"][j]
            p = {k: int(original[key+"_"+k][j]) for k in "DL"}
            if h:
                for k, rec in scores.pop(i).items():
                    value = score(rec["scores"], int(h))
                    p[k] = 1 if value > 1e-12 else -1 if value < -1e-12 else 0
            else:
                p.update(dict.fromkeys("FEO", p["D"]))
            require(p.keys() == total.keys(), "incomplete")
            for k, v in p.items():
                require(v == data[key+k][t], "decision")
                total[k] += int(v == a)
            flips["help"] += int(p["E"] == a and p["F"] != a)
            flips["hurt"] += int(p["E"] != a and p["F"] == a)
        row = output[key]["rows"]["all"]
        require(total == row["correct"] and not scores, "count")
        require(flips["help"] == row["E_vs_F"]["gain"] and
                flips["hurt"] == row["E_vs_F"]["harm"], "paired changes")
        report[key] = dict(correct=total, changes=flips, decisions=len(total)*len(y), **stats)
    dump(out, dict(verified=report, results=digest(results)))
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in "source old root pin results out".split():
        cli.add_argument(name, type=str if name == "pin" else Path)
    verify(*vars(cli.parse_args()).values())
