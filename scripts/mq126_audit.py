"""Recompute MQ126 from MQ109 boxes and raw masks by distance transforms.

python -B scripts/mq126_audit.py RUN PIN MQ108 MQ109 MQ106 MQ88 MQ105 NEW_JSON
Rebuild the sealed outputs, paid requests, hit flags, stages and ceilings.
The best-IoU bins and attribution of repaired questions are post-score checks.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_inputs import REGISTRY, PAIR
from mq107_detect import INPUT
from mq107_check import choice, hit
from mq109_check import overlap, pool
from mq125_score import REPORT
import mq126_score as scoring

LIMITS = "d8e2b6fa3ad02c61510e0c32dda5a6571c1495d6cb056f49d392ee8d06f2fe72"
KEYS = ("PT", "K", "U", "W5", "W")


def rectangle(box, hands):
    import cv2
    region = np.zeros((270, 480), np.uint8)
    x, y, w, h = np.rint(np.array(box)/4).astype(int)
    region[y:h+1, x:w+1] = 1
    d = cv2.distanceTransform(1-region, cv2.DIST_L2, 3)
    coverage = []
    for x, y, w, h in np.rint(np.array(hands)/4).astype(int):
        coverage.append(float((d[y:h+1, x:w+1] <= 3).mean()))
    margin = coverage[1]-coverage[0]
    mid = np.array([box]+hands).reshape(3, 2, 2).mean(axis=1)
    if abs(margin) <= 1e-10 or not region.any():
        a, b = np.linalg.norm(mid[1:]-mid[0], axis=1)
        margin = (a-b)/1920
    return int(np.sign(margin)) if abs(margin) > 1e-10 else 0, min(coverage) > 0, abs(coverage[1]-coverage[0])


def rebuild(r, raw):
    slots, masks, pending = [], {}, {}
    selected = {v for v in r["selected"].values() if v is not None}
    hands = r["regions"]["local"]
    for j, box in enumerate(r["boxes"]):
        vote, ask, margin = rectangle(box, hands) if hands else (0, False, None)
        slots.append(vote)
        if ask:
            pending[j] = margin
        if j in selected:
            mask = np.unpackbits(np.frombuffer(raw.pop((r["sha"], tuple(box))), np.uint8)).reshape(270, 480)
            masks[j] = choice(box, hands, mask)[1]["S"] if hands and mask.any() else vote
    return slots, masks, pending


def indices(r):
    sel = r["selected"]
    g = {sel[k] for k in "GON"}
    return {"PT": sel["P"], "U": g.pop() if len(g) == 1 else sel["P"]}


def replay(r, record, paid):
    slots, masks, _ = record
    out = {}
    for k, j in indices(r).items():
        slot = 0 if j is None else masks[j] if paid[k] else slots[j]
        out[k] = [j, slot, int(paid[k])]
    p, slot, cost = out["PT"]
    for k in ("K", "W", "W5"):
        out[k] = out["PT"]
        if not slot:
            continue
        if k == "K":
            j = indices(r)["U"]
        else:
            coeff = np.array([f["P"] for f in r["features"]])
            def rank(i):
                return np.dot(coeff, [overlap(r["boxes"][i], b) for b in r["boxes"]]), i == p, -i
            j = max([p]+[i for i, v in enumerate(slots) if v == slot and (k == "W" or i in masks)], key=rank)
        if j != p and slots[j] == slot:
            out[k] = [j, slots[j], cost]
    return out


def evaluate(r, record, out, gt, ref, gold):
    slots, masks, _ = record
    ok = {s for s, b in zip((-1, 1), r["regions"]["same"]) if hit(b, ref["hands"], gold)}
    iou = [overlap(b, gt["box"]) for b in r["boxes"]]
    good = {i for i, v in enumerate(iou) if v >= .5}
    flags = {k: [j in good, s in ok, j in good and s in ok] for k, (j, s, _) in out.items()}
    paid = any(masks[i] in ok for i in good & masks.keys())
    free = {j for j in good if slots[j] in ok}
    optimistic = bool(good-masks.keys() and ok)
    old = 0 if free & masks.keys() else 1 if paid else None
    known = 0 if free else old
    extra = 1 if known is None and optimistic else known
    status = None
    if old is None:
        status = ("no_target" if not good else "contact" if good & masks.keys() else "unselected",
                  "new_B" if free else "missing_S" if optimistic else "exhausted")
    same = flags["PT"][2] or (flags["PT"][1] and any(slots[j] == out["PT"][1] for j in good))
    return dict(flags=flags, status=status, prices=(old, known, extra), same=same, maximum=max(iou, default=0.))


def recount(groups, data, panel):
    for k in KEYS:
        vals = [[all(q in data and data[q]["flags"][k][a] for q in g) for g in groups] for a in range(3)]
        for key, v in zip(("object", "hand", "joint"), vals, strict=True):
            require(sum(v) == panel["hits"][k][key], "hit totals")
            if k != "PT":
                for base in (("PT", "W5") if k == "W" else ("PT",)):
                    a = ("object", "hand", "joint").index(key)
                    b = [all(q in data and data[q]["flags"][base][a] for q in g) for g in groups]
                    t = panel["changes"][k+"-"+base][key]
                    require((t["gain"], t["loss"]) == (sum(x and not y for x, y in zip(v, b)),
                            sum(y and not x for x, y in zip(v, b))), "paired changes")
    for index, name in enumerate(("old", "measured", "optimistic")):
        fees = [sum(data[q]["prices"][index] for q in g) for g in groups if
                all(q in data and data[q]["prices"][index] is not None for q in g)]
        require(sum(fees) <= 320 and panel["ceilings"][name] == dict(joint=len(fees), minimum_cost=sum(fees),
                zero_cost=fees.count(0)), "joint ceiling")
    require(sum(all(q in data and data[q]["same"] for q in g) for g in groups) == panel["same_B"], "B only")


def main(run, pin, old, previous, source, registry, pairing, out):
    import cv2
    cv2.setNumThreads(1)
    result = load(run/"results.json", pin)
    require(result["code"] == digest(Path(scoring.__file__)), "scorer")
    meta = seal(run/"blind", result["pin"])
    seal(run/"selected", meta["selected"])
    seal(source/"visor", INPUT)
    masks, controls = pool(previous, load(previous/"results.json", REPORT), old)
    limits = load(previous/"limits.json", LIMITS)
    choices = load(previous/"selection/choices.json")
    observed = [rebuild(r, masks) for r in choices]
    require(not masks and controls == 4, "mask completeness")
    paid = {}
    for k in ("PT", "U"):
        requests = [(pending[indices(r)[k]], i) for i, (r, (_, _, pending)) in enumerate(zip(choices, observed))
                    if indices(r)[k] in pending]
        paid[k] = {i for _, i in sorted(requests)[:320]}
    inputs = load(run/"selected/routes.json")
    predictions = load(run/"blind/outputs.json")
    refs = load(source/"visor/join.json")
    targets = load(source/"visor/prompts.json")
    rows = load(registry/"data/rows.json", REGISTRY)
    pairs = [list(map(tuple, x)) for x in load(pairing/"contact/pairs.json", PAIR)]
    data = {}
    for i, (r, z, a, p, ref, gt) in enumerate(zip(choices, observed, inputs, predictions, refs, targets, strict=True)):
        require(r["sha"] == gt["sha"] == a["sha"] == p["sha"] and z[0] == a["B"], "binding or B")
        decisions = replay(r, z, {k: i in v for k, v in paid.items()})
        require(dict(decisions, sha=r["sha"]) == p, "policy replay")
        key = x, y = ref["i"], ref["j"]
        data[key] = evaluate(r, z, decisions, gt, ref, rows[x]["gold"][y])
    for name, groups in (("pairs", pairs), ("queries", [(q,) for g in pairs for q in g])):
        panel = result[name]
        require(limits[name]["obj_pool"] == panel["object_any"] and
                limits[name]["both_pool"] == panel["both_any"], "MQ109")
        recount(groups, data, panel)
    bins = Counter()
    for flag, name in ((True, "hit"), (False, "miss")):
        sample = [v for v in data.values() if v["flags"]["PT"][1] == flag and v["status"]]
        cells = Counter(v["status"] for v in sample)
        if not flag:
            cells["no_target", "exhausted"] += 794-len(data)
        for k, values in result["old_unreachable"][name]["cells"].items():
            require(all(cells[k, j] == n for j, n in values.items()), "stage")
        if flag:
            iou = [v["maximum"] for v in sample if v["status"][0] == "no_target"]
            bins.update("zero" if x == 0 else "below_quarter" if x < .25 else "quarter_to_half" for x in iou)
    source_gains = {}
    for k in KEYS[1:]:
        fixes = [v for v in data.values() if not v["flags"]["PT"][2] and v["flags"][k][2]]
        source_gains[k] = dict(old_unreachable=sum(v["status"] is not None for v in fixes),
                               old_reachable=sum(v["status"] is None for v in fixes))
    report = dict(result=pin, frames=len(data), controls=controls, B=sum(len(z[0]) for z in observed),
                  S=sum(len(z[1]) for z in observed), decisions=len(data)*len(KEYS),
                  posthoc_best_iou=bins, posthoc_gains=source_gains)
    dump(out, report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "pin", "old", "previous", "source", "registry", "pairing", "out"):
        p.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(p.parse_args()))
