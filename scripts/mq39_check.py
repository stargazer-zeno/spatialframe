"""Offline self-comparison and same-photo negative controls, no model calls.

Usage: python -B scripts/mq39_check.py MQ16 MQ8 MQ37_RUN HALPE_JSON NEW_DIR
Writes a private cohort record and aggregate JSON. No QA answers are read.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

from mq8_data import dump, digest, pair
from mq23_join import PINS, training, iou
from mq33_inputs import ensure, image
from mq39_inputs import rows, sources, PIN
from mq39_track import link, state_of, STATES, analyze


def controls(path):
    ensure(digest(path) == PINS["halpe_train_v1.json"], "Halpe version")
    data = json.loads(path.read_bytes())
    images = {r["id"]: r for r in data["images"]}
    people = defaultdict(list)
    ids = set()
    for a in data["annotations"]:
        im = images[a["image_id"]]
        key = training(im["file_name"])
        k = a["keypoints"]
        ensure(im["source"] == "hico" and not a["iscrowd"] and len(k) == 408
               and a["id"] not in ids, "pose")
        ids.add(a["id"])
        pose = [(x, y, int(v == 2)) for x, y, v in zip(k[:39:3], k[1:39:3], k[2:39:3])]
        x, y, w, h = a["bbox"]
        people[key].append(((im["width"], im["height"]), (x, y, x+w, y+h), pose))
    ensure(len(ids) == len(images) == 41712, "inventory")
    counts = defaultdict(Counter)
    for group in people.values():
        seen = defaultdict(set)
        for (size, box, a), (other, region, b) in combinations(group, 2):
            ensure(size == other, "photo size")
            status = link(a, b, size)["status"]
            for key in ("all", "overlap" if iou(box, region) >= .3 else "low_overlap"):
                counts[key]["pairs"] += 1
                counts[key][status] += 1
                seen[key].add(status)
        for key, states in seen.items():
            counts[key]["photos"] += 1
            counts[key]["photos_with_clear"] += int("clear" in states)
    return dict(instances=len(ids), photos=len(people), comparison=dict(counts))


def run(first, archive, prior, halpe, out):
    out.mkdir()
    code = sources()
    smoke = {r[0] for r in rows(first, archive, prior, "smoke")}
    items = rows(first, archive, prior, "full")
    records, counts = [], defaultdict(Counter)
    for row in items:
        i, im, a, _ = row
        with image(im) as rgb:
            size = rgb.size
        state = STATES[state_of(a, size)]
        same = link(a, a, size)
        # Exercise the full-frame interface without pretending to detect anyone.
        raw = dict(i=i, sha=im["sha"], det={"person": []}, boxes=[[0, 0, *size]], joints=[a])
        anon, info = analyze(row, raw)
        ensure(anon["frame"] == pair(a, *size)[0] and not anon["track"]
               and not info["subject_verified"] and info["fallback"] == "H", "frame check")
        records.append(dict(i=i, sha=im["sha"], smoke=i in smoke, state=state, self_link=same))
        for key in ("all", state):
            counts[key]["n"] += 1
            counts[key][same["status"]] += 1
            counts[key]["smoke"] += int(i in smoke)
    dump(out/"cohort.json", records)
    result = dict(model_forward=False, mirror_self=dict(counts), halpe=controls(halpe))
    ensure(sources() == code, "code drift")
    dump(out/"summary.json", result)
    dump(out/"seal.json", dict(code=code, prior=PIN, halpe=PINS["halpe_train_v1.json"],
                              files={f: digest(out/f) for f in ("summary.json", "cohort.json")}))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("first", "archive", "prior", "halpe", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
