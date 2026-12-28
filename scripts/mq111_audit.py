"""Recount occlusion effects and decision transitions from raw scores.

python -B scripts/mq111_audit.py MQ90 MQ110 RUN RESULTS NEW_JSON
Use independent arithmetic, without loading derived decisions.
"""
import argparse
from pathlib import Path
import math

import numpy as np

from mq8_data import digest, dump, read
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_auto import LABELS
from mq90_score import LOCKED
from mq106_inputs import DINO
from mq110_audit import overlap
from mq111_queue import BLIND
from mq111_geometry import pairs


def score(scores, h):
    def red_blue(v):
        red = math.exp(v[6])+math.exp(v[7])
        blue = math.exp(v[8])+math.exp(v[9])
        return math.log(blue/red)
    return h*(red_blue(scores[0])-red_blue(scores[1]))/2


def verify(root, old, run, path, out):
    stats = load(path)
    seal(root/"locked", LOCKED)
    seal(root/"replay", DINO)
    seal(old/"blind", BLIND)
    labels = load(root/"corrected/labels.json", LABELS)
    source = load(root/"locked/decisions.json")
    boxes = load(root/"replay/decisions.json")
    choices = load(old/"blind/choices.json")
    truth = load(root/"locked/evidence.json")
    active = {}
    area = changed = 0
    for r, pair in pairs(run/"paired", stats["pins"]["inputs"]):
        i = r["i"]
        if source[i]["panel"] != "transfer":
            continue
        require(r["sha"] == source[i]["sha"], "image")
        y, x = np.where(pair[0])
        u, v = np.where(pair[1])
        require(np.array_equal(x+r["dx"], v) and np.array_equal(y+r["dy"], u), "shape")
        changed += int(r["rank"] > 0)
        area += len(x)
        active[i] = r
    transfer = [i for i, r in enumerate(source) if r["panel"] == "transfer"]
    methods = ("B", "contrast", "diff", "target_only", "sham", "reverse", "masked", "control")
    for key in MODELS:
        folder = run/(key+"_raw")
        seal(folder, stats["pins"]["raw"][key])
        items = {r["i"]: r["values"] for r in read(folder/"scores.jsonl")}
        require(items.keys() == active.keys(), "all and only paired rows")
        effects = []
        counts = np.zeros((len(methods), 2, 3), int)
        for i in transfer:
            base = source[i][key]["N"]
            actual = labels[i]["y"]
            k = choices[i]["picks"]["pose"]["P"]
            hit = k is not None and overlap(boxes[i]["boxes"][k], truth[i]["obj"])
            sides = np.full(len(methods), base)
            if i in active:
                b, t, c = [score(items[i][a]["scores"], active[i]["h"]) for a in "BTC"]
                delta = c-t
                effects.append(delta*actual)
                vectors = np.array([b, b+delta, delta, b+(b-t), b+(b-c), b-delta, t, c])
                sides = np.where(abs(vectors) > 1e-12, np.sign(vectors), base)
                require(sides[0] == base, "changed neutral")
            match = sides == actual
            for j, ok in enumerate([True, hit]):
                if ok:
                    counts[:, j, 0] += match
                    counts[:, j, 1] += match & (base != actual)
                    counts[:, j, 2] += ~match & (base == actual)
        model = stats["models"][key]
        require(abs(np.mean(effects)-model["effects"]["main"]["mean"]) < .0000051, "main effect")
        for i, name in enumerate(methods):
            for j, metric in enumerate(["side", "joint"]):
                col = model["counts"][name][metric]
                require(counts[i, j].tolist() == [col[k] for k in ("candidate", "gain", "harm")],
                        "count mismatch")
    receipt = dict(rows=len(transfer), pairs=len(active), changed=changed, pixels_per_arm=area,
                   decisions=len(transfer)*len(methods)*len(MODELS), methods=methods, models=MODELS,
                   input=digest(path), code=digest(Path(__file__)))
    print(receipt)
    dump(out, receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", type=Path, nargs=5)
    verify(*cli.parse_args().paths)
