"""Validate MQ34 full captures and apply fixed weights, called by mq34_score.

No answer access. The marked branches are conditional diagnostics only.
"""
import numpy as np
from mq8_data import checked, digest
from mq16_fit import load, require
from mq23_transfer import verify
from mq34_joint import apply, frozen, MODELS
from mq34_views import fingerprint, lower, margins, SCENES
from mq34_vlm import binding


def orientation(record, slots):
    require(record["subject_verified"] is False and record["fallback"] == "H", "not conditional")
    result = {}
    for scene in SCENES:
        info = record["marks"][scene]["middle"]
        ok = info["reason"] == "ok"
        side = info.get("left_index")
        require(ok == (slots[scene] is not None) and
                ((ok and type(side) is int and side in (0, 1)) or (not ok and side is None)),
                "inconsistent mark")
        result[scene] = 1-2*side if ok else 0
    return result


def evidence(jobs, records, diagnostics):
    require(len(jobs) == len(diagnostics), "row count")
    cursor = 0
    original, colors, sides = [], [], []
    for (i, _, requests, slots), info in zip(jobs, diagnostics):
        logits = {}
        for s in requests:
            require(cursor < len(records), "missing inputs")
            item = dict(records[cursor])
            logits[s[0]] = item.pop("scores")
            require(item == fingerprint(i, s), "wrong row, prompt or pair")
            cursor += 1
        a, u = margins(requests, slots, logits)
        original.append(a)
        colors.append(u)
        sides.append(orientation(info, slots))
    require(cursor == len(records), "extra inputs")
    return {k: (np.array(original), np.array([u[k] for u in colors]),
                np.array([s[k] for s in sides])) for k in SCENES}


def reconstruct(target, public, idx, folds, archive, fit):
    first, second, capture, *outputs = target
    mode, jobs = lower(first, second, capture, public, idx)
    require(mode == "full" and len(jobs) == 369 and len(outputs) == 2, "full runs only")
    indices = np.array([i for i, *_ in jobs])
    info = checked(capture, "diagnostics.jsonl", "seal.json")
    result = {k: {} for k in SCENES}
    inputs = dict(capture=digest(capture/"seal.json"), subject_verified=False, fallback="H")
    for key, folder in zip(("q4", "q8"), outputs):
        seal = load(folder/"seal.json")
        require(key in MODELS and set(seal["files"]) == {"config.json", "logits.jsonl"},
                "incomplete seal")
        verify(folder, seal["files"])
        require(load(folder/"config.json")["binding"] == binding(key, archive, capture, mode),
                "capture binding")
        records = checked(folder, "logits.jsonl", "seal.json")
        require(seal["n"] == len(jobs) and seal["inputs"] == len(records), "input count")
        inputs[key] = dict(seal=digest(folder/"seal.json"), count=len(records))
        data, weights = frozen(fit, key)
        for scene, (a, u, h) in evidence(jobs, records, info).items():
            result[scene][key] = apply(data, weights, indices, folds, a, u, h)
    return result, inputs
