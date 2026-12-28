"""Test separate decision and reporting regions using frozen MQ107 slots.

python -B scripts/mq107_support.py read RUN MQ106 AUTO_PIN ARM_PIN NEW
python -B scripts/mq107_support.py score NEW PIN MQ106 MQ88 MQ105 RUN NEW_JSON
All proposals are committed before reading references. Keep the original left/right slot order.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from mq8_data import digest, dump
from mq33_routing import suppressed
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_geometry import dilation
from mq89_stats import compare
from mq106_capture import unpack
from mq106_inputs import PAIR, REGISTRY, SEED
import mq107_arm as arm
from mq107_detect import INPUT
from mq107_read import center, read, detect_rows, RAW
from mq107_score import match, convert, frozen

SCHEMES = "HZPA"
CONTRASTS = ("SB", "SV", "VB")


def contains(b, p):
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def support(slot, other, pool, arms):
    def distinct(b):
        return contains(b, center(slot)) and not contains(b, center(other))
    x, y, u, v = slot
    w, h = (u-x)/2, (v-y)/2
    zoom = [max(0, x-w), max(0, y-h), min(1920, u+w), min(1080, v+h)]
    p = max([slot]+[b for b in pool if distinct(b)], key=area)
    a, b, c, d = next((box for box in arms if distinct(box)), slot)
    return dict(H=slot, Z=zoom, P=p, A=[min(a, x), min(b, y), max(c, u), max(d, v)])


def build(folder, prior, auto_pin, arm_pin, out):
    import cv2
    cv2.setNumThreads(1)
    auto, first = frozen(folder, "auto", auto_pin)
    pool, _ = detect_rows(folder/"hands_raw", seal(folder/"auto", auto_pin)["raw"])
    raw = folder/"arm_raw"
    cfg = seal(raw, arm_pin)
    require(cfg["code"] == digest(Path(arm.__file__)) and cfg["inputs"] == INPUT and
            cfg["plan"] == digest(arm.PROTOCOL) and all(first[k] == cfg["stats"][k]
            for k in ("model", "revision", "seed", "images", "versions")), "arm lock")
    arms = [json.loads(line) for line in (raw/"raw.jsonl").read_text().splitlines()]
    prompts = load(prior/"visor/prompts.json", load(prior/"visor/seal.json", INPUT)["files"]["prompts.json"])
    masks = prior/"visor_raw"
    seal(masks, RAW)
    grids = unpack(masks/"masks.bin", load(masks/"records.json"))
    result = []
    kernel = dilation()
    for row, im, detected, extra, m in zip(auto, prompts, pool, arms, grids, strict=True):
        require(row["sha"] == im["sha"] == detected["sha"] == extra["sha"], "photo")
        boxes, rejected = suppressed(extra["raw"], "arm", (1920, 1080))
        require([list(b) for b in boxes] == extra["boxes"] and rejected == extra["rejected"], "arms")
        slots = row["hands"]
        choices = [support(s, slots[1-i], detected["boxes"], boxes) for i, s in enumerate(slots)]
        panels = {}
        for key in SCHEMES:
            hands = [c[key] for c in choices]
            vote = read(im["box"], hands, m, kernel)["votes"] if key != "H" else row["votes"]
            panels[key] = dict(hands=hands, votes=vote)
        result.append(dict(sha=im["sha"], arms=len(boxes), panels=panels))
    require(len(result) == 764, "inventory")
    out.mkdir()
    dump(out/"votes.json", result)
    dump(out/"seal.json", dict(auto=auto_pin, arm=arm_pin, stats=cfg["stats"], code=digest(Path(__file__)),
              plan=digest(arm.PROTOCOL), files={"votes.json": digest(out/"votes.json")}))
    print("sealed", len(result), digest(out/"seal.json"))


def score(out, pin, prior, mq88, mq105, run, output):
    meta = seal(out, pin)
    require(meta["code"] == digest(Path(__file__)) and meta["plan"] == digest(arm.PROTOCOL), "design")
    items = load(out/"votes.json")
    given = prior/"visor"
    seal(given, INPUT)
    refs = load(given/"join.json")
    photos = load(given/"prompts.json")
    rows = load(mq88/"data/rows.json", REGISTRY)
    pairs = [tuple(map(tuple, g)) for g in load(mq105/"contact/pairs.json", PAIR)]
    profiles = {k: {} for k in ("selected", "strict")}
    for kind in profiles:
        for key in SCHEMES:
            for rule in ("local", "same"):
                profiles[kind][key+"_"+rule] = {}
    coverage = {s: Counter() for s in SCHEMES}
    reachable = {s: set() for s in SCHEMES}
    for item, ref, p in zip(items, refs, photos, strict=True):
        require(item["sha"] == p["sha"], "reference order")
        i, j = q = (ref["i"], ref["j"])
        y = rows[i]["gold"][j]
        h = item["panels"]["H"]
        for key, panel in item["panels"].items():
            slots, identity = match(panel["hands"], ref["hands"])
            coverage[key]["changed"] += int(panel["hands"] != h["hands"])
            coverage[key]["double"] += int(bool(identity))
            coverage[key]["swapped"] += int(identity < 0)
            if y in slots:
                reachable[key].add(q)
            for rule, votes in (("local", h["votes"]), ("same", panel["votes"])):
                name = key+"_"+rule
                profiles["selected"][name][q] = convert(votes, slots)
                profiles["strict"][name][q] = {k: v*identity for k, v in votes.items()}
    metrics, paired = {}, {}
    queries = [(q,) for group in pairs for q in group]
    for key in SCHEMES:
        coverage[key]["reachable"] = len(reachable[key])
        coverage[key]["reachable_pairs"] = sum(all(q in reachable[key] for q in g) for g in pairs)
    for kind, table in profiles.items():
        metrics[kind] = {}
        paired[kind] = {}
        for name, mapping in table.items():
            require(len(mapping) == 764, "eligibility")
            for (q,) in queries:
                mapping.setdefault(q, dict.fromkeys("DBRCVS", 0))
            if name == "H_same":
                continue
            s = compare(rows, mapping, pairs, CONTRASTS, boot=kind == "selected")
            t = compare(rows, mapping, queries, ())
            metrics[kind][name] = dict(hits=s["hits"], changes=s["changes"], single=t["hits"])
            print(kind, name, s["hits"], t["hits"])
        for k in "SV":
            alt = {q: {name: table[name][q][k] for name in table} for q, in queries}
            tests = [(s+"_local", "H_local") for s in "ZPA"] + [(s+"_local", s+"_same")
                     for s in "ZPA"] + [("A_local", "P_local"), ("A_local", "Z_local")]
            paired[kind][k] = compare(rows, alt, pairs, tests, boot=kind == "selected")["changes"]
        base = load(run/"results.json")
        require(base["auto"] == meta["auto"] and base["metrics"][kind]["pairs"]["hits"]
                == metrics[kind]["H_local"]["hits"], "original replay")
    data = dict(seal=pin, plan=meta["plan"], capture=meta["stats"], seed=SEED, counts=coverage,
                panels=metrics, paired=paired, arm_frames=sum(x["arms"] > 0 for x in items))
    dump(output, data)
    print(output.resolve(), coverage, paired["selected"]["S"]["A_local-H_local"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["read", "score"])
    parser.add_argument("values", nargs="+")
    cli = parser.parse_args()
    a = cli.values
    if cli.mode == "read":
        build(Path(a[0]), Path(a[1]), a[2], a[3], Path(a[4]))
    else:
        score(Path(a[0]), a[1], *map(Path, a[2:]))
