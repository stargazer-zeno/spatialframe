"""Independently recount the eight emitted conditions and historical L from raw logits.

python -B scripts/mq112_audit.py MQ90 MQ110 RUN RESULTS NEW_JSON
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_auto import LABELS
from mq90_score import LOCKED
from mq106_inputs import DINO
from mq110_audit import overlap
from mq111_audit import score
from mq111_queue import BLIND

ARMS = ("B", "C", "R1", "M1", "R2", "M2", "R3", "M3", "L")


def recount(group, k, old, gold, hit, responses, report):
    values = []
    for i in group:
        baseline = old[i][k]["L"]
        predictions = dict.fromkeys(ARMS, baseline)
        if old[i]["state"] == 3:
            h = old[i]["h"]
            require(h in (-1, 1), "hand order")
            z = {a: score(x["scores"], h) for a, x in responses[i].items()}
            for a in ARMS[:-1]:
                v = z.get(a, z["B"])
                predictions[a] = int(v > 1e-12) - int(v < -1e-12)
        values.append([int(predictions[a] == gold[i]) for a in ARMS])
    x = np.array(values)
    for method, summary in report["counts"].items():
        columns = [j for j, a in enumerate(ARMS) if a.startswith(method)]
        correct = x[:, columns].mean(1)
        orig = x[:, 0]
        counts = [correct.sum(), sum(correct[j] for j, i in enumerate(group) if hit[i]),
                  correct[orig == 0].sum(), (1-correct[orig == 1]).sum()]
        expected = [summary[a] for a in ("side", "joint", "gain", "harm")]
        np.testing.assert_allclose(counts, expected, atol=.000051, rtol=0)
    return x[:, 1]-x[:, 0]


def verify(prev, frozen, run, result, out):
    stats = load(result)
    pins = stats["pins"]
    seal(run/"views", pins["inputs"])
    seal(prev/"locked", LOCKED)
    seal(prev/"replay", DINO)
    seal(frozen/"blind", BLIND)
    old = load(prev/"locked/decisions.json")
    truth = load(prev/"locked/evidence.json")
    detected = load(prev/"replay/decisions.json")
    selected = load(frozen/"blind/choices.json")
    gold = [r["y"] for r in load(prev/"corrected/labels.json", LABELS)]
    groups = {name: [i for i, r in enumerate(old) if r["panel"] == name] for name in ("source", "crossed")}
    groups["both"] = groups["source"]+groups["crossed"]
    hits = {}
    for i in groups["both"]:
        rank = selected[i]["picks"]["pose"]["P"]
        hits[i] = rank is not None and overlap(detected[i]["boxes"][rank], truth[i]["obj"])
    responses = {}
    for m in MODELS:
        folder = run/(m+"_raw")
        seal(folder, pins["raw"][m])
        responses[m] = {r["i"]: r["values"] for r in read(folder/"scores.jsonl")}
        require(len(responses[m]) == 140, "capture")
    for name, group in groups.items():
        panel = stats["panels"][name]
        a, b = [recount(group, m, old, gold, hits, responses[m], panel[m]) for m in MODELS]
        require(panel["repeat"] == dict(shared_gain=int((a+b == 2).sum()), shared_harm=int((a+b == -2).sum()),
                                        opposite=int((a*b < 0).sum())), "model agreement")
    active = [r["moves"] for r in load(run/"views/views.json") if "moves" in r]
    total = []
    for moves in active:
        require(len({(v["dx"], v["dy"]) for v in moves.values()}) == 7, "duplicate shift")
        for name, v in moves.items():
            if name.startswith("M"):
                require(v["inside"] == moves["C"]["inside"] and
                        abs(v["shift"]-moves["C"]["shift"]) <= .1, "layout")
                total.append(v["overlap"])
    summary = dict(decisions=len(groups["both"])*len(ARMS)*len(MODELS), active=len(active),
                   matched=len(total), any_overlap=sum(t > 0 for t in total),
                   half_overlap=sum(t >= .5 for t in total), code=digest(Path(__file__)), input=digest(result))
    dump(out, summary)
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", type=Path, nargs=5)
    verify(*cli.parse_args().paths)
