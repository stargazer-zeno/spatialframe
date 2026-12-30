"""Post-hoc availability audit for MQ154 without changing any prediction.

python -B scripts/mq154_gaps.py PAIRS DETECT SCORED NEW_JSON
Decomposes losses in the two sealed actor/object arms. Uses training references.
"""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from mq8_data import digest, dump, read
from mq23_join import iou, valid
from mq77_inputs import seal, load
from mq77_policy import require
from mq154_images import PAIRS
from mq154_score import identify


def prefilter(raw, size):
    boxes = []
    for r in raw:
        b = [min(max(x, 0.), limit) for x, limit in zip(r["box"], size*2)]
        if valid(b, *size):
            boxes.append(b)
    return boxes


def support(boxes, targets, strict):
    if strict:
        return set(identify(b, targets) for b in boxes) >= {0, 1}
    # Optimistic actor support, ignoring uniqueness margin but requiring two boxes.
    left, right = [[i for i, box in enumerate(boxes) if iou(box, p) >= .5] for p in targets]
    return any(i != j for i, j in product(left, right))


def run(pairs, detect, scored, out):
    meta = load(scored/"seal.json")
    seal(scored, digest(scored/"seal.json"))
    require(meta["pairs"] == PAIRS, "pairs")
    seal(pairs, PAIRS)
    seal(detect, meta["detect"])
    detail = load(scored/"detail.json")
    records = {r["sha"]: r for r in read(detect/"raw.jsonl")}
    given, truth = load(pairs/"given.json"), load(pairs/"truth.json")
    c = Counter()
    for row in load(pairs/"panel.json"):
        i = row["index"]
        refs = given[i]["people"], truth[i]["target"]
        d = detail["detected_both"][str(i)]
        h = detail["detected_objects"][str(i)]
        actors, objects = d["info"]["actors_available"], h["info"]["can_pair"]
        c[f"people_{int(actors)}_objects_{int(objects)}"] += 1
        record = records.get(row["sha"])
        if record is None:
            c["missing_image"] += 1
            continue
        for k, boxes in zip(("actors", "objects"), refs):
            pool = record[k]["boxes"]
            stages = dict(decoded=prefilter(record[k]["raw"], row["size"]),
                          retained=pool, leading_two=pool[:2])
            for stage, proposals in stages.items():
                c[k+"_"+stage] += support(proposals, boxes, k == "objects")
        require(objects == support(record["objects"]["boxes"], refs[1], True), "objects")
        require(not actors or support(record["actors"]["boxes"][:2], refs[0], False), "people")
        c["multiple_without_both"] += h["info"]["boxes"] >= 2 and not objects
        c["given_person_joint_loss_one_box"] += (h["info"]["boxes"] == 1 and
                                                  h["outcome"]["cover"]["singles"] == 1)
        for arm, result in (("given", h), ("auto", d)):
            x, y = result["outcome"]["joint"], result["outcome"]["horizontal"]
            c[arm+"_joint_only"] += x["both"] and not y["both"]
            c[arm+"_horizontal_only"] += y["both"] and not x["both"]
    dump(out, c)
    print(c)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in "pairs detect scored out".split():
        cli.add_argument(field, type=Path)
    run(**vars(cli.parse_args()))
