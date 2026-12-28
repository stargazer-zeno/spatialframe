"""Isolate the image and single queried noun for MQ108, or package detected SAM requests.

python -B scripts/mq108_inputs.py names MQ106 MQ88 NEW
python -B scripts/mq108_inputs.py masks NAMES PIN DETECTIONS DET_PIN NEW
Only use the reference join at name export and at post-seal scoring.
"""
import argparse
import json
from pathlib import Path
import re

from mq8_data import digest, dump
from mq33_routing import suppressed
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_inputs import REGISTRY, path_of, save
from mq107_detect import INPUT

PLAN = Path(__file__).resolve().parents[1]/"reports/mq108_nouns/protocol.md"


def names(previous, registry, out):
    rows = load(registry/"data/rows.json", REGISTRY)
    folder = previous/"visor"
    meta = load(folder/"seal.json", INPUT)
    refs = load(folder/"join.json", meta["files"]["join.json"])
    photos = load(folder/"prompts.json", meta["files"]["prompts.json"])
    requests, index = [], []
    for link, img in zip(refs, photos, strict=True):
        i, j = link["i"], link["j"]
        row = rows[i]
        noun = row["targets"][j]["name"]
        require(path_of(row) == img["file"] and re.fullmatch(r"[a-z]+(?:[ /][a-z]+)*", noun), "request")
        requests.append(dict(file=img["file"], sha=img["sha"], noun=noun))
        index.append([i, j])
    require(len(requests) == len(set(map(tuple, index))) == 764, "count")
    out.mkdir()
    dump(out/"requests.json", requests)
    dump(out/"index.json", index)
    dump(out/"seal.json", dict(plan=digest(PLAN), code=digest(Path(__file__)), previous=INPUT,
            files={p: digest(out/p) for p in ("requests.json", "index.json")}))
    print(len(requests), len({r["noun"] for r in requests}), digest(out/"seal.json"))


def inputs(path, pin):
    meta = load(path/"seal.json", pin)
    require(meta["code"] == digest(Path(__file__)) and meta["plan"] == digest(PLAN)
            and meta["previous"] == INPUT, "protocol")
    items = load(path/"requests.json", meta["files"]["requests.json"])
    require(len(items) == 764 and [x["sha"] for x in items] == sorted({x["sha"] for x in items})
            and all(set(x) == {"file", "sha", "noun"} for x in items), "exposed fields")
    return items


def detections(path, pin, source, raw_pin):
    import mq108_detect
    meta = seal(source, raw_pin)
    require(meta["code"] == digest(Path(mq108_detect.__file__)) and
            meta["plan"] == digest(PLAN) and meta["inputs"] == pin, "detector")
    raw = [json.loads(line) for line in (source/"raw.jsonl").read_text().splitlines()]
    table = inputs(path, pin)
    for req, row in zip(table, raw, strict=True):
        boxes, bad = suppressed(row["raw"], req["noun"], (1920, 1080))
        require(req["sha"] == row["sha"] and row["boxes"] == [list(b) for b in boxes]
                and bad == row["rejected"], "selection")
    return table, raw, meta["stats"]


def masks(path, pin, source, raw_pin, out):
    table, raw, _ = detections(path, pin, source, raw_pin)
    keep = [(dict(file=req["file"], sha=req["sha"], box=row["boxes"][0]), dict(i=i))
            for i, (req, row) in enumerate(zip(table, raw, strict=True)) if row["boxes"]]
    # Use the real legacy serialization API. Stamp this stage and the detector lineage separately.
    save(out, "visor", keep, dict(protocol=digest(PLAN), names=pin, raw=raw_pin,
                                 photos=len(table), selected=len(keep)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("names", "masks"))
    cli.add_argument("values", nargs="+")
    args = cli.parse_args()
    a = args.values
    if args.stage == "names":
        names(*map(Path, a))
    else:
        masks(Path(a[0]), a[1], Path(a[2]), a[3], Path(a[4]))
