"""MQ151 training archive adapters for mq151_run.

Prepare reads fixed tool choices only. Label joins run after the input seal.
Queries without any visual observation remain in the original denominators.
"""
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq23_join import iou
from mq30_data import plan
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_score import SIZES, LOCKED
from mq101_audit import answers
from mq106_inputs import PAIR, REGISTRY, DINO
from mq107_score import match, convert
from mq108_check import object_ok
from mq125_inputs import PIN
from mq126_score import collect as visor_locked
from mq127_replay import OUTPUTS
from mq128_select import OLD
from mq128_score import collect as hico_locked
from mq138_score import sealed
from mq150_data import run, HICO, MIRROR, CROSS, same


def visual(raw, boxes, hands, votes, base, w5, **info):
    """The historical tool output belongs only to its original action."""
    require(len(raw["scores"]) == len(boxes) == len(votes) and len(hands) in (0, 2), "geometry")
    require(all(v in (-1, 0, 1) for v in votes), "slot range")
    for j, s in (base, w5):
        require((j in range(len(boxes)) if boxes else j is None) and s in (-1, 0, 1), "choice")
    require(base[1] == w5[1] and (base == w5 or (base[1] and votes[w5[0]] == base[1])), "W5")
    return dict(sha=raw["sha"], boxes=boxes, hands=hands, votes=votes, scores=raw["scores"],
                base=base, w5=w5, **info)


def visor_inputs(root):
    old, src = run(root, "109_select")/"selection", run(root, "126_pool")
    seal(old, PIN)
    log = seal(src/"blind", OUTPUTS)
    seal(src/"selected", log["selected"])
    rows = []
    for raw, r, v in zip(load(old/"choices.json"), load(src/"selected/routes.json"),
                         load(src/"blind/outputs.json"), strict=True):
        require(raw["sha"] == r["sha"] == v["sha"] and raw["boxes"] == r["boxes"]
                and raw["regions"] == r["regions"] and raw["selected"]["P"] == v["PT"][0]
                and v["PT"][2] == v["W5"][2], "VISOR alignment")
        rows.append(visual(raw, r["boxes"], r["regions"]["local"], r["B"],
                           v["PT"][:2], v["W5"][:2], fee=v["PT"][2], region=r["regions"]["same"]))
    require(len(rows) == 764 and sum(x["fee"] for x in rows) == 320, "VISOR cost")
    return rows


def hico_inputs(root):
    src = run(root, "128_hico")
    old, prev = run(root, "110_hico")/"blind", run(root, "90_grounding")/"replay"
    seal(old, OLD)
    seal(prev, DINO)
    seal(src/"selected", seal(src/"blind", HICO)["selected"])
    rows = {p: [] for p in SIZES}
    for raw, d, r, z in zip(load(old/"choices.json"), load(prev/"decisions.json"),
                            load(src/"selected/routes.json"), load(src/"blind/outputs.json"), strict=True):
        require(raw["sha"] == d["sha"] == r["sha"] == z["sha"] and d["votes"] == raw["votes"]["wrist"]
                and raw["picks"]["pose"]["P"] == r["p"], "HICO alignment")
        boxes, p, w = d["boxes"], r["p"], r["w"]
        require((boxes[p] if boxes else None) == r["boxes"]["P"]
                and (boxes[w] if boxes else None) == r["boxes"]["W5"], "frozen boxes")
        votes = d["votes"] or [0]*len(boxes)
        require((votes[p] if boxes else 0) == r["slot"], "frozen wrist")
        panel = rows[z["panel"]]
        require(len(panel) == z["i"], "HICO index")
        panel.append(visual(raw, boxes, raw["regions"]["pose"], votes, [p, r["slot"]],
                            [w, r["slot"]], fallback=[z["fallback"][m] for m in MODELS]))
    for k, items in rows.items():
        require(len(items) == SIZES[k][0], "HICO coverage")
    return rows


def prepare(root, folder):
    source = run(root, "138_integrated")
    d, rows, votes = sealed(source, MIRROR)
    fees = array(source/"blind/costs.npz")
    require(len(votes) == 15 and set(votes) == set(fees), "arms")
    folder.mkdir()
    dump(folder/"inputs.json", dict(visor=visor_inputs(root), **hico_inputs(root)))
    dump(folder/"routes.json", rows["Full"])
    np.savez(folder/"mirror.npz", **d, **votes, **{"cost_"+k: v for k, v in fees.items()})


def different(box, target, pool):
    """Only count an isolated non-target annotation cluster. No identity inference."""
    unique = list(dict.fromkeys(tuple(b) for b in pool))
    require(tuple(target) in unique, "reference pool")
    clusters = []
    for b in unique:
        linked = [c for c in clusters if any(iou(a, b) >= .5 for a in c)]
        clusters = [c for c in clusters if c not in linked]+[[b]+sum(linked, [])]
    hits = [c for c in clusters if any(iou(a, box) >= .5 for a in c)]
    return len(hits) == 1 and tuple(target) not in hits[0]


def reference(x, target, valid, group, fold=-1, pool=None, **other):
    overlap = [float(iou(b, target)) for b in x["boxes"]]
    require(all((v >= .5) == object_ok(b, target) for b, v in zip(x["boxes"], overlap)), "IoU")
    alternate = [bool(pool and different(b, target, pool)) for b in x["boxes"]]
    return dict(overlap=overlap, alt=alternate, valid=valid, group=group, fold=fold, **other)


def visor_truth(root, items):
    src, old, reg, pairing = [run(root, s) for s in ("126_pool", "106_masks", "88_binding", "105_probe")]
    pairs, people, data = visor_locked(src, OUTPUTS, run(root, "125_credit"), old, reg, pairing)
    table = load(reg/"data/rows.json", REGISTRY)
    require(len(pairs) == len(load(pairing/"contact/pairs.json", PAIR)), "pairing")
    require(all(table[i]["unique"] and table[i]["clean"] for i, j in people), "VISOR selection")
    used, refs = {}, []
    for n, (x, obj, link) in enumerate(zip(items, load(old/"visor/prompts.json"),
                                          load(old/"visor/join.json"), strict=True)):
        i, j = q = link["i"], link["j"]
        require(q in people and q not in used and x["sha"] == obj["sha"], "VISOR join")
        used[q] = n
        mapping = match(x["region"], link["hands"])[0]
        valid = [s for s in (-1, 1) if convert({"s": s}, mapping)["s"] == table[i]["gold"][j]]
        ref = reference(x, obj["box"], valid, people[q], table[i]["fold"])
        for k, action in (("PT", x["base"]), ("W5", x["w5"])):
            idx, s = action
            good = idx is not None and ref["overlap"][idx] >= .5
            hand = s in valid
            require((good, hand, good and hand) == data[q]["flags"][k], "PT/W5 reproduction")
        refs.append(ref)
    for i, j in people:
        if (i, j) not in used:
            used[i, j] = len(refs)
            refs.append(dict(group=people[i, j], fold=table[i]["fold"]))
    require(len(refs) == 794 and len({(v["group"], v["fold"]) for v in refs}) == 23, "person split")
    return refs, [[used[a], used[b]] for a, b in pairs]


def hico_truth(root, panels):
    src = run(root, "90_grounding")
    truth = hico_locked(run(root, "128_hico"), HICO, src)
    seal(src/"locked", LOCKED)
    evidence = {r["sha"]: r for r in load(src/"locked/evidence.json")}
    cross = run(root, "142_external")/"cross"
    seal(cross, CROSS)
    near = {r["hico"] for r in load(cross/"pairs.json")}
    nouns = {r["name"] for panel in truth.values() for r, *_ in panel if r["sha"] in near}
    out = {}
    for k, panel in truth.items():
        refs = []
        for x, (r, answers_by_model, target, y) in zip(panels[k], panel, strict=True):
            require(r["sha"] == x["sha"] and y in (-1, 1), "HICO join")
            for m, f in zip(MODELS, x["fallback"]):
                require((x["base"][1] or f) == answers_by_model[m]["P"] == answers_by_model[m]["W5"],
                        "HICO fallback")
            refs.append(reference(x, target, [y], r["name"], pool=evidence[r["sha"]]["pool"],
                                  clean=r["name"] not in nouns))
        out[k] = refs
    return out


def mirror_truth(root, z):
    source = run(root, "16_body")
    y, photos = answers(source, z["ids"])
    require(photos == set(z["sha"]) and len(y) == 609, "training questions")
    fold = plan(source)[2][z["ids"]]
    require(len(set(z["group"])) == len(set(zip(z["group"], fold))) == 484, "folds")
    return y, fold
