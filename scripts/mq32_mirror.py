"""Make a private, question-only cue list and audit historical box availability.

Called by mq32_audit on the MQ31 training run. Rewritten historical questions
are used only for a wording check. Never return old boxes to the proposer.
"""
from collections import Counter
import json
from pathlib import Path
import re

from mq8_data import checked, digest
from mq16_fit import require
from mq23_join import valid
from mq32_subject import route

RUN = "eef51fc5ec7ff6fe2b0f0b77a47f1961eb79439a5f51a16687b4fa212727ece9"
ANN = Path("data/annotations/pipeline_1k_v1")
PINS = {"inputs.jsonl": "478c84871c8f4ce43482ed53721f7891cbe191319661cf7eafa4f09e9f4c2edd",
        "review_geometry.jsonl": "d6a468c895c12a9c60931cf19e979c6105f8fbc5b507ed3003df18fe481e7de3"}


def whitelist(folder, items):
    for name, pin in PINS.items():
        require(digest(folder/name) == pin, "legacy source changed")
    selected = {}
    for line in (folder/"inputs.jsonl").read_text().splitlines():
        hit = re.search(r'"image_sha256": "([a-f0-9]{64})"', line)
        if not hit or hit[1] not in items or '"split": "train"' not in line or '"frame": "body"' not in line:
            continue
        r = json.loads(line)
        p = r["pair_id"]
        require(r["frame"] == "body" and r["split"] == "train" and r["accepted"] and
                r["image_sha256"] == hit[1] and p == "mq_"+hit[1][:20] and p not in selected and
                r["part"] == "lower" and Path(r["image"]).name == items[hit[1]][0]["name"],
                "legacy matching")
        selected[p] = r
    return selected


def audit(folder, out):
    require(digest(folder/"seal.json") == RUN, "wrong MQ31 seal")
    images, jobs = [checked(folder, name+".jsonl", "seal.json") for name in ("images", "actions")]
    items = {v["sha"]: (v, q) for v, q in zip(images, jobs)}
    require(len(images) == len(jobs) == len(items) == 369, "training population")
    routes = {k: Counter() for k in ("foot", "leg")}
    counts, refs = Counter(), Counter()
    with (out/"requests.jsonl").open("x") as dest:
        for job in jobs:
            require(set(job) == {"question", "part"}, "unexpected metadata")
            cue, noun = route(job["question"])
            routes[job["part"]][cue] += 1
            if noun:
                refs[noun] += 1
            print(json.dumps(dict(cue=cue, noun=noun)), file=dest)

    selected = whitelist(ANN, items)
    buckets = {}
    seen = set()
    with (ANN/"review_geometry.jsonl").open() as f:
        for line in f:
            hit = re.match(r'\{"pair_id": "(mq_[0-9a-f]{20})"', line)
            if not hit or hit[1] not in selected:
                continue
            key = hit[1]
            rec = json.loads(line)
            g, src = rec["geometry"], selected[key]
            image, job = items[src["image_sha256"]]
            w, h = image["size"]
            box = g["owner_box"]
            require(rec["pair_id"] == key and key not in seen and rec["accepted"] and
                    rec["evidence_verified"] is False and valid(box, w, h) and
                    g.get("split", "train") == "train" and g.get("sample_id", key) in (key, key+"_body")
                    and g.get("image_sha256", image["sha"]) == image["sha"], "legacy geometry")
            seen.add(key)
            machine = g.get("machine") or {}
            boxes = machine.get("grounding_boxes", [])
            labels = machine.get("grounding_labels", [])
            require(len(boxes) == len(labels), "detector fields")
            counts.update(records=1, machine=int(bool(machine)), nonempty=int(bool(boxes)),
                          with_person=int("person" in labels), multi=int(labels.count("person") > 1),
                          same_wording=int(job["question"].strip() == src["question"].strip()))
            x, y, u, v = box
            cue, _ = route(job["question"])
            for name in ("all", job["part"], "plain" if cue == "plain" else "explicit", cue+"_cue"):
                buckets.setdefault(name, Counter()).update(
                    n=1, outside=int(not (x <= w/2 <= u and y <= h/2 <= v)))
    require(seen == set(selected), "missing reviews")
    return dict(routes=routes, objects=refs, historical=counts, centrality=buckets)
