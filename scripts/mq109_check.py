"""Independent arithmetic and outcome checks for MQ109.

python -B scripts/mq109_check.py RUN RESULT_PIN MQ108 MQ106 MQ88 MQ105 NEW_JSON
Use original packed pixels, verify every S vote and decompose recovered pairs.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from mq8_data import dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_inputs import REGISTRY, PAIR
from mq107_detect import INPUT
from mq107_check import choice
from mq108_inputs import inputs
from mq109_select import NAMES, OBJECTS, MODES
from mq109_read import OLD, SAM


def overlap(b, other):
    x, y, a, h = b
    l, t, r, v = other
    inter = max(0, min(a, r)-max(x, l))*max(0, min(h, v)-max(y, t))
    return inter/((a-x)*(h-y)+(r-l)*(v-t)-inter)


def pool(root, report, old):
    data, checks = {}, 0
    batches = [(old/"masks", OLD, old/"sam_raw", SAM)]
    meta = seal(root/"blind", report["seal"])
    plan = seal(root/"selection", meta["selection"])
    for batch, info in zip(plan["batches"], report["capture"], strict=True):
        tag = batch["tag"]
        batches.append((root/"selection"/tag, plan["files"][tag+"/seal.json"],
                        root/"fresh_raw"/tag, info["seal"]))
    for directory, pin, output, stamp in batches:
        seal(directory, pin)
        require(seal(output, stamp)["inputs"] == pin, "pairing")
        with (output/"masks.bin").open("rb") as src:
            for r in load(directory/"prompts.json"):
                bits = src.read(16200)
                require(len(bits) == 16200, "packed length")
                key = r["sha"], tuple(r["box"])
                if key in data:
                    require(data[key] == bits, "control mismatch")
                    checks += 1
                data[key] = bits
            require(not src.read(1), "unused bytes")
    require(checks == len(batches)-1, "missing control")
    return data, checks


def run(root, pin, old, prior, registry, pairing, output):
    import cv2
    cv2.setNumThreads(1)
    report = load(root/"results.json", pin)
    data, checks = pool(root, report, old)
    seal(prior/"visor", INPUT)
    seal(old/"objects2_raw", OBJECTS)
    detector = [json.loads(line) for line in (old/"objects2_raw/raw.jsonl").read_text().splitlines()]
    requests = inputs(old/"names", NAMES)
    pairs = load(pairing/"contact/pairs.json", PAIR)
    rows = load(registry/"data/rows.json", REGISTRY)
    table = load(root/"selection/choices.json")
    decisions = load(root/"blind/votes.json")
    truth = load(prior/"visor/prompts.json")
    refs = load(prior/"visor/join.json")
    ok, nouns, different = {}, {}, Counter()
    count = used = 0
    for im, det, r, v, gt, ref in zip(requests, detector, table, decisions, truth, refs, strict=True):
        i, j = q = ref["i"], ref["j"]
        require(im["sha"] == det["sha"] == r["sha"] == v["sha"] == gt["sha"], "identity")
        y = int(rows[i]["gold"][j] == 1)
        nouns[q] = im["noun"]
        ok[q] = {}
        local, combined = r["regions"]["local"], r["regions"]["same"]
        for idx, b in enumerate(det["boxes"]):
            candidates = [d["score"] for d in det["raw"] if d["label"].strip().lower() == im["noun"]
                          and np.array_equal(np.clip(d["box"], 0, [1920, 1080]*2), b)]
            require(max(candidates) == r["scores"][idx], "confidence")
        votes = {}
        for mode in MODES:
            rank = r["selected"][mode]
            target = None if rank is None else det["boxes"][rank]
            if rank not in votes:
                slot = 0
                if target is not None:
                    bits = data.pop((r["sha"], tuple(target)))
                    if local:
                        m = np.unpackbits(np.frombuffer(bits, np.uint8)).reshape(270, 480)
                        require(m.any(), "empty mask needs separate fallback check")
                        _, cv = choice(target, local, m)
                        slot = cv["S"]
                        used += 1
                votes[rank] = slot
            pick = votes[rank]
            frozen = v["panels"][mode]["votes"]
            require(pick == frozen["S"], "S mismatch")
            different[mode] += int(pick != frozen["T"])
            count += 1
            obj = bool(target and overlap(target, gt["box"]) >= .5)
            matches = [overlap(combined[int(pick > 0)], b) for b in ref["hands"]] if pick else [0, 0]
            hand = matches[y] >= .5 and matches[y] > matches[1-y]
            ok[q][mode] = dict(hand=hand, object=obj, both=obj and hand)
    require(not data and count == 3820, "readout")
    totals = {}
    groups = [tuple(map(tuple, pair)) for pair in pairs]
    wins, lost, by_noun = Counter(), 0, Counter()
    def correct(group, mode, what):
        return all(q in ok and ok[q][mode][what] for q in group)
    for metric in ("object", "hand", "both"):
        for level, units in (("pairs", groups), ("queries", [(q,) for group in groups for q in group])):
            hits = {m: sum(correct(g, m, metric) for g in units) for m in MODES}
            require(hits == report["results"][metric][level]["hits"], "count drift")
            totals[metric+"_"+level] = hits
    for group in groups:
        delta = int(correct(group, "P", "both"))-int(correct(group, "F", "both"))
        if all(q in nouns for q in group):
            require(len({nouns[q] for q in group}) == 1, "matched name")
            by_noun[nouns[group[0]]] += delta
        if delta < 0:
            lost += 1
        if delta > 0:
            label = (not correct(group, "F", "object"), not correct(group, "F", "hand"))
            wins[{(True, False): "object_only", (False, True): "hand_only", (True, True): "both"}[label]] += 1
    nets = [sum(by_noun.values())-v for v in by_noun.values()]
    result = dict(source=pin, controls=checks, grids_with_hands=used, slots=count, routed_changes=dict(different),
                  recovered=dict(wins), lost=lost, nouns=len(nets), improved_nouns=sum(v > 0 for v in by_noun.values()),
                  omit_noun=[min(nets), max(nets)], totals=totals)
    dump(output, result)
    print(output.resolve(), count, used, checks, wins, lost, different, result["omit_noun"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("pin")
    cli.add_argument("paths", type=Path, nargs=5)
    a = cli.parse_args()
    run(a.root, a.pin, *a.paths)
