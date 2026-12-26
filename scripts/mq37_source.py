"""MQ37 pose provenance and post-prediction training evidence checks for mq37_run."""
import math
import numpy as np

from mq8_data import candidate, pair, digest, checked, DATA
from mq16_fit import load, require
from mq20_evidence import inventory, inside


def state_of(joints, size):
    w, h = size
    require(w > 0 and h > 0 and np.shape(joints) == (133, 3) and np.isfinite(joints).all(), "joints")
    first, second = [candidate(joints, k, w, h) for k in (0, 1)]
    if first is None or second is None:
        return int(second is not None)-int(first is not None)
    if first[0] == second[0] or math.dist(first, second) < max(8, .035*min(w, h)):
        return 2
    return 3


def positions(archive, idx, ids, h):
    people, anchors = [checked(archive, p+".jsonl", "pose.seal.json") for p in ("teacher", "regions")]
    table = {t["id"]: (t, a) for t, a in zip(people, anchors)}
    require(len(table) == len(people) == len(anchors) == 264, "tool records")
    states, locations = [], {}
    for i, orientation in zip(ids, h):
        t, a = table[idx[i]["id"]]
        require(t["id"] == a["id"] and t["evidence_verified"] is False, "record binding")
        state = state_of(t["joints"], t["size"])
        xy, left = pair(t["joints"], *t["size"])
        require(a["points"] == xy and t["left_index"] == left and
                orientation == (0 if left is None else 1-2*left)
                and (state == 3) == bool(xy), "pose differs")
        states.append(state)
        locations[i] = xy
    return np.array(states, dtype=np.int8), locations


def evidence(public, idx, ids, gold, locations, failures, masks):
    """Read training annotation provenance and legacy assistance only after sealing."""
    import json
    import re
    path = DATA/"annotations.jsonl"
    require(digest(path) == load(DATA/"manifest.json")["outputs"][path.name], "annotations")
    wanted = {idx[i]["id"] for i in ids}
    matched = {}
    with path.open() as f:
        for line in f:
            lead = re.match(r'^\s*\{\s*"id"\s*:\s*"([0-9a-f]+)"', line)
            require(lead is not None, "annotation key")
            if lead[1] not in wanted:
                continue
            item = json.loads(line)
            if item["id"] in wanted:
                require(item["id"] not in matched and item["training_eligible"], "annotation record")
                matched[item["id"]] = item["evidence_verified"]
    require(set(matched) == wanted and all(v is False for v in matched.values()), "changed verification")
    by_id = {"mq_"+public[i]["sha"][:20]: i for i in ids}
    require(len(by_id) == len(ids), "duplicate image")
    pilot = inventory(by_id, public, True)
    extra = inventory(by_id, public, False)
    require(not set(pilot).intersection(extra), "duplicate assistance")
    assist = {**pilot, **extra}
    boxes = np.array([i in assist for i in ids])
    conflict = np.zeros(len(ids), bool)
    unique = np.zeros(len(ids), bool)
    for j, i in enumerate(ids):
        if i in assist:
            box, side = assist[i]
            conflict[j] = (side == "right") != (gold[j] == 1)
            unique[j] = inside(locations[i], box) == 1
    common = failures["q4"]["joint"] & failures["q8"]["joint"]
    def summarize(mask):
        return dict(n=int(mask.sum()), independent=0, assisted=int(boxes[mask].sum()),
                    conflicting=int(conflict[mask].sum()), one_point_in_box=int(unique[mask].sum()))
    return {k: summarize(mask) for k, mask in {
        **masks, "q4_joint": failures["q4"]["joint"], "q8_joint": failures["q8"]["joint"],
        "both_joint": common, "either_joint": failures["q4"]["joint"] | failures["q8"]["joint"]
    }.items()}
