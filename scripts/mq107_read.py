"""Separate geometry readouts for supplied and automatically located hands.

python -B scripts/mq107_read.py given MQ106 NEW
python -B scripts/mq107_read.py auto MQ106 NEW --raw RAW --pin RAW_PIN
The auto path reads no reference hand coordinates. Both reuse only the archived object prompts and masks.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq33_routing import suppressed
from mq77_inputs import load, seal
from mq77_policy import require
from mq88_data import sign
from mq89_geometry import decision, dilation, measure, simple
from mq106_capture import unpack
from mq106_read import human_box
import mq107_detect as detector

RAW = "b29466082ca52a0fb02d56ed9bf148832c2c5be8f1e4ea888ea0f169c89d3bae"
OLD = "900bdd8b53181038d49dcb0e2577c56b7064e89fb5597700e6e4499e63045e59"
SHAPES = "BRCVS"
ARMS = "D"+SHAPES


def center(b):
    return ((b[0]+b[2])/2, (b[1]+b[3])/2)


def select(boxes):
    if len(boxes) < 2:
        return [], "single" if boxes else "none"
    hands = sorted(boxes[:2], key=center)
    if center(hands[0])[0] == center(hands[1])[0]:
        return [], "tie"
    if any(not human_box(b).any() for b in hands):
        return [], "empty"
    return hands, "valid"


def read(box, hands, mask, kernel):
    n, (r, c, v) = simple(mask)
    require(n > 0, "unexpected empty object")
    data = dict(parts=n, votes=dict.fromkeys(ARMS, 0))
    if hands:
        dist = [math.dist(center(box), center(h)) for h in hands]
        d = sign((dist[0]-dist[1])/1920)
        stats = measure([human_box(h) for h in hands], [human_box(box), r, c, v, mask], kernel)
        data["votes"]["D"] = d
        for key, value in zip(SHAPES, stats["values"], strict=True):
            data["votes"][key] = decision(stats["den"], value, d)
        data.update(stats)
    return data


def detect_rows(folder, pin):
    meta = seal(folder, pin)
    require(meta["code"] == digest(Path(detector.__file__)) and meta["inputs"] == detector.INPUT
            and meta["plan"] == digest(detector.PLAN) and meta["stats"]["images"] == 764, "detector")
    result = []
    for line in (folder/"raw.jsonl").read_text().splitlines():
        row = json.loads(line)
        boxes, rejected = suppressed(row["raw"], "hand", (1920, 1080))
        require([list(b) for b in boxes] == row["boxes"] and rejected == row["rejected"], "box policy")
        result.append(row)
    return result, meta["stats"]


def run(mode, source, out, raw, pin):
    import cv2
    cv2.setNumThreads(1)
    inp = source/"visor"
    meta = load(inp/"seal.json", detector.INPUT)
    prompts = load(inp/"prompts.json", meta["files"]["prompts.json"])
    masks = source/"visor_raw"
    require(seal(masks, RAW)["inputs"] == detector.INPUT, "mask source")
    records = load(masks/"records.json")
    grids = unpack(masks/"masks.bin", records)
    if mode == "given":
        require(raw is None and pin is None, "given inputs")
        seal(source/"visor_blind", OLD)
        old = load(source/"visor_blind/votes.json")
        table = load(inp/"join.json", meta["files"]["join.json"])
        capture = None
    else:
        require(raw and pin, "detector pin")
        table, capture = detect_rows(raw, pin)
    result = []
    kernel = dilation()
    for i, (p, m, rec, row) in enumerate(zip(prompts, grids, records, table, strict=True)):
        require(p["sha"] == rec["sha"], "wrong image")
        boxes = row["hands"] if mode == "given" else row["boxes"]
        hands, status = select(boxes)
        answer = read(p["box"], hands, m, kernel)
        if mode == "given":
            ref = old[i]
            require(ref["sha"] == p["sha"] and hands == boxes and
                    answer["votes"]["D"] == ref["fallback"] and
                    all(answer["votes"][k] == v for k, v in ref["votes"].items()), "MQ106 replay")
        else:
            require(row["sha"] == p["sha"], "wrong hand photo")
        result.append(dict(sha=p["sha"], hands=hands, count=len(boxes), status=status, **answer))
    require(len(result) == 764, "population")
    out.mkdir()
    dump(out/"votes.json", result)
    dump(out/"seal.json", dict(mode=mode, code=digest(Path(__file__)), plan=digest(detector.PLAN),
              inputs=detector.INPUT, masks=RAW, raw=pin, capture=capture,
              files={"votes.json": digest(out/"votes.json")}))
    print(mode, len(result), sum(bool(a["hands"]) for a in result), digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("given", "auto"))
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--pin")
    run(**vars(cli.parse_args()))
