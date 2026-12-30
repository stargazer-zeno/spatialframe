"""Freeze label-blind allocations, then score MQ154 development pairs.

python -B scripts/mq154_score.py PAIRS INPUTS INPUT_PIN DETECT RAW_PIN NEW
Writes private per-query decisions before opening target references, then aggregates.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from mq8_data import digest, dump, read
from mq23_join import iou, match
from mq31_audit import interval
from mq33_routing import suppressed
from mq77_inputs import load, seal
from mq77_policy import require
from mq154_assign import METHODS, select
from mq154_detect import requests
from mq154_images import PAIRS
from mq154_pairs import PIN, PLAN


def validate(raw, noun, size):
    boxes, rejected = suppressed(raw["raw"], noun, size)
    require([list(b) for b in boxes] == raw["boxes"] and rejected == raw["rejected"], "replay")
    return boxes


def freeze(actors, objects):
    actions = select(actors, objects)
    reverse = select(actors[::-1], objects)
    require(all(actions[k][::-1] == reverse[k] for k in METHODS), "actor order leak")
    return dict(actors=actors, objects=objects, actions=actions)


def decisions(pairs, inputs, input_pin, detect, raw_pin):
    require(digest(PLAN) == PIN and seal(pairs, PAIRS)["plan"] == PIN, "protocol")
    views = requests(inputs, input_pin)
    require(load(inputs/"seal.json", input_pin)["pairs"] == PAIRS, "population pin")
    meta = seal(detect, raw_pin)
    require(meta["plan"] == PIN and meta["inputs"] == input_pin and
            meta["code"] == digest(Path(__file__).with_name("mq154_detect.py")), "detector")
    rows = load(pairs/"given.json")
    panel = {r["sha"]: r for r in load(pairs/"panel.json")}
    require(len(panel) == 48 and len({r["index"] for r in panel.values()}) == 48, "duplicates")
    given = [freeze(r["people"], r["pool"]) for r in rows]
    layers = {"given_all": dict(enumerate(given)), "given_sample": {},
              "detected_objects": {}, "detected_both": {}}
    detections = {}
    for v, item in zip(views, read(detect/"raw.jsonl"), strict=True):
        require(item["sha"] == v["sha"] and v["sha"] in panel, "raw order")
        detections[v["sha"]] = item
    for sha, row in panel.items():
        i = row["index"]
        r = rows[i]
        require(Path(row["path"]).name == r["file"] and r["size"] == row["size"]
                and r["noun"] == row["noun"], "panel key")
        people, boxes = [], []
        if sha in detections:
            pred = detections[sha]
            people = validate(pred["actors"], "person", row["size"])[:2]
            boxes = validate(pred["objects"], row["noun"], row["size"])
        layers["given_sample"][i] = given[i]
        layers["detected_objects"][i] = freeze(r["people"], boxes)
        layers["detected_both"][i] = freeze(people, boxes)
    return rows, layers, meta["metrics"]


def align(actors, refs, size):
    candidates = [dict(box=b, size=size, position=i) for i, b in enumerate(actors)]
    aligned = [match(p, size, candidates) for p in refs]
    if any(isinstance(m, str) for m in aligned) or aligned[0] == aligned[1]:
        return None
    return [m["position"] for m in aligned]


def identify(box, target):
    a, b = [iou(box, obj) for obj in target]
    if max(a, b) < .5 or a == b:
        return None
    return int(a < b)


def evaluate(pred, target, order):
    mapping = [identify(box, target) for box in pred["objects"]]
    reachable = 0 in mapping and 1 in mapping
    info = dict(actors_available=order is not None, boxes=len(mapping),
                targets_found=len(set(mapping)-{None}), can_pair=reachable and order is not None)
    outcome = {}
    for method, action in pred["actions"].items():
        selected = list(action) if order is None else [action[p] for p in order]
        ref = [mapping[x] if x is not None and order is not None else None for x in selected]
        hits = sum(t == i for i, t in enumerate(ref))
        answered = None not in selected
        outcome[method] = dict(both=hits == 2, singles=hits, complete=answered,
                               same=answered and selected[0] == selected[1],
                               changed=answered and selected[0] != selected[1],
                               swapped=ref == [1, 0])
        require(hits < 2 or info["can_pair"], "ceiling")
    return dict(info=info, outcome=outcome)


def summarize(rows, scores):
    count = Counter()
    methods = {k: Counter() for k in METHODS}
    grouped = defaultdict(list)
    diff = Counter()
    by_noun = defaultdict(Counter)
    for idx, record in scores.items():
        info, res = record["info"], record["outcome"]
        count["actor_pair"] += info["actors_available"]
        count["reachable"] += info["can_pair"]
        count["found_"+str(info["targets_found"])] += 1
        count["multi"] += info["boxes"] >= 2
        count["empty"] += info["boxes"] == 0
        for k in METHODS:
            methods[k].update(res[k])
        change = int(res["joint"]["both"])-int(res["cover"]["both"])
        grouped[rows[idx]["file"]].append(change)
        diff[change] += 1
        by_noun[rows[idx]["noun"]].update(n=1, joint=res["joint"]["both"],
                                          cover=res["cover"]["both"], budget=info["can_pair"])
    return dict(n=len(scores), flow=count, methods=methods, gained=diff[1], harmed=diff[-1],
                difference=interval(grouped), nouns=by_noun)


def run(pairs, inputs, input_pin, detect, raw_pin, out):
    rows, layers, metrics = decisions(pairs, inputs, input_pin, detect, raw_pin)
    out.mkdir()
    dump(out/"decisions.json", layers)
    dump(out/"seal.json", dict(pairs=PAIRS, inputs=input_pin, detect=raw_pin, plan=PIN,
                              code={p.name: digest(p) for p in Path(__file__).parent.glob("mq154*.py")},
                              files={"decisions.json": digest(out/"decisions.json")}))
    refs = load(pairs/"truth.json", load(pairs/"seal.json", PAIRS)["files"]["truth.json"])
    require(len(refs) == len(rows), "denominators")
    results, records = {}, {}
    for k, layer in layers.items():
        resolved = {}
        for i, pred in layer.items():
            order = (align(pred["actors"], rows[i]["people"], rows[i]["size"])
                     if k == "detected_both" else [0, 1])
            resolved[i] = evaluate(pred, refs[i]["target"], order)
        results[k] = summarize(rows, resolved)
        records[k] = resolved
    dump(out/"detail.json", records)
    dump(out/"summary.json", dict(results=results, metrics=metrics, cohort=load(pairs/"stats.json"),
                                  images=load(inputs/"seal.json", input_pin)["coverage"]))
    for k, r in results.items():
        print(k, r["n"], dict(r["flow"]), {m: v["both"] for m, v in r["methods"].items()},
              r["gained"], r["harmed"], r["difference"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in "pairs inputs input_pin detect raw_pin out".split():
        cli.add_argument(field, type=str if field.endswith("_pin") else Path)
    run(**vars(cli.parse_args()))
