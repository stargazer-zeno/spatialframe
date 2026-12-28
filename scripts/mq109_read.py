"""Join deduplicated candidate masks by image and exact coordinates and seal all MQ109 votes.

python -B scripts/mq109_read.py SELECTION PIN MQ108 FRESH MANIFEST NEW
Fresh manifest is a sha256sum of each new capture seal in the order of the input layers.
No reference labels or privileged boxes are consulted.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq77_inputs import load, seal
from mq77_policy import require
import mq106_capture as capture
from mq108_read import decide, routing
import mq109_select as policy

OLD = "c77ae4e83e294fb701e72109caa3b0c59d0104fc7655d8569dd073300f98a2b4"
SAM = "b0c23c67ee60adf3e1d0b7b599a8eef8df2de1ccbc517189f35d0d56070233be"


def lookup(req):
    return req["sha"], tuple(req["box"])


def records(prompts, pin, raw, receipt):
    meta = seal(raw, receipt)
    seal(prompts, pin)
    kind, requests = capture.prompts(prompts, pin)
    require(kind == "visor" and meta["inputs"] == pin and meta["model"] == capture.PINS and
            meta["code"] == digest(Path(capture.__file__)), "mask provenance")
    info = load(raw/"records.json")
    grids = capture.unpack(raw/"masks.bin", info)
    require(len(grids) == meta["stats"]["images"], "record count")
    data = {}
    for req, row, m in zip(requests, info, grids, strict=True):
        require(req["sha"] == row["sha"] and lookup(req) not in data and m.shape == (270, 480),
                "invalid association")
        data[lookup(req)] = (m, row["quality"])
    return data, meta["stats"]


def combine(plan, root, old, fresh, pins):
    data, _ = records(old/"masks", OLD, old/"sam_raw", SAM)
    original = set(data)
    require(len(original) == 680, "source count")
    stats = []
    for item, receipt in zip(plan["batches"], pins, strict=True):
        name = item["tag"]
        folder = root/name
        pin = plan["files"][name+"/seal.json"]
        cov = load(folder/"seal.json", pin)["coverage"]
        require(cov["choices"] == plan["files"]["choices.json"] and
                cov["protocol"] == plan["plan"] and cov["objects"] == policy.OBJECTS, "selection")
        extra, summary = records(folder, pin, fresh/name, receipt)
        common = set(extra) & set(data)
        require(len(common) == 1 and common <= original and len(extra) == item["new"]+1, "duplicates")
        key = common.pop()
        m, quality = extra.pop(key)
        require(np.array_equal(m, data[key][0]) and abs(quality-data[key][1]) < 1e-5, "old control drift")
        stats.append(dict(seal=receipt, control=True, new=item["new"], capture=summary))
        data.update(extra)
    return data, stats


def evaluate(box, regions, mask):
    local = decide(box, regions["local"], mask)
    gate = routing(local)
    votes = local["votes"]
    answer = dict(B=votes["B"], V=votes["V"], S=votes["S"],
                  U=decide(box, regions["same"], mask)["votes"]["S"],
                  T=votes["S"] if gate["ask"] else votes["B"])
    return dict(votes=answer, ask=gate["ask"])


def run(selection, pin, old, fresh, manifest, out):
    import cv2
    cv2.setNumThreads(1)
    plan = seal(selection, pin)
    require(plan["code"] == digest(Path(policy.__file__)) and plan["plan"] == digest(policy.PLAN),
            "modified choices")
    pins = [s.split()[0] for s in manifest.read_text().splitlines()]
    data, stats = combine(plan, selection, old, fresh, pins)
    table = load(selection/"choices.json")
    results, used = [], set()
    for row in table:
        decisions = {}
        for rank in set(row["selected"].values()):
            box = m = None
            if rank is not None:
                box = row["boxes"][rank]
                key = (row["sha"], tuple(box))
                used.add(key)
                m = data[key][0]
            decisions[rank] = evaluate(box, row["regions"], m)
        results.append(dict(sha=row["sha"], panels={k: decisions[v] for k, v in row["selected"].items()}))
    require(len(results) == 764 and used == set(data), "unused or missing results")
    out.mkdir()
    dump(out/"votes.json", results)
    dump(out/"seal.json", dict(selection=pin, sam=SAM, code=digest(Path(__file__)),
              plan=plan["plan"], stats=stats, files={"votes.json": digest(out/"votes.json")}))
    print(out.resolve(), len(results), len(data), "including 680 previous", digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("paths", nargs=4, type=Path)
    a = p.parse_args()
    run(a.root, a.pin, *a.paths)
