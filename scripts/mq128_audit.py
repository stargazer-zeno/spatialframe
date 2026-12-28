"""Recount MQ128 HICO choices independently after scoring.

python -B scripts/mq128_audit.py RUN RESULT_PIN MQ90 CAPTURE MQ110 NEW_JSON
Uses clipped raw detections, frozen hand bounds and the original wrist coordinates.
Post-hoc diagnostic: count upper bounds for localization with P's hand fixed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from mq8_data import digest, dump, read
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_auto import LABELS
from mq90_score import LOCKED, SIZES
from mq106_inputs import DINO
from mq109_check import overlap
from mq110_audit import wrist, overlap as hit
import mq128_score as scorer

KEYS = ("Top", "P", "F", "W5")


def reconstruct(d, ref, c):
    """Use the first compatible member of the retained prefix to own each raw candidate."""
    boxes, size = d["boxes"], ref["size"]
    valid = []
    for a in d["raw"]:
        if a["label"].strip().lower() == ref["name"].replace("_", " ") and a["score"] > .25:
            b = np.clip(a["box"], 0, size*2).tolist()
            if b[0] < b[2] and b[1] < b[3]:
                valid.append((-a["score"], b))
    groups = []
    for neg, b in sorted(valid):
        idx = next((i for i in range(len(groups)) if overlap(b, boxes[i]) >= .7), len(groups))
        if idx == len(groups):
            require(boxes[idx] == b, "suppression")
            groups.append([])
        groups[idx].append((-neg, b))
    require(len(groups) == len(boxes), "groups")
    if not boxes:
        return dict.fromkeys(KEYS), 0, 0, [], [], None, None
    selected = c["picks"]["pose"]
    hands = c["regions"]["pose"]
    votes = [wrist(ref["wrists"], b, 0) if c["enabled"] else 0 for b in boxes]
    p = selected["P"]
    possible = []
    w = p
    if hands:
        hs = np.reshape(np.array(hands), (2, 2, 2))
        centers = hs.mean(axis=1)
        widths = hs[:, 1]-hs[:, 0]
        mass = []
        for b, g in zip(boxes, groups, strict=True):
            dx = centers-np.clip(centers, b[:2], b[2:])
            cost = np.min(((dx/widths)**2).sum(axis=1))
            mass.append(g[0][0]/(1+cost))
        require(p == int(np.argmax(mass)), "P")
        if votes[p]:
            possible = [i for i in range(len(boxes)) if i in selected.values() and votes[i] == votes[p]]
            def support(i):
                return float(np.dot(mass, [overlap(boxes[i], b) for b in boxes])), i == p, -i
            w = max(possible, key=support)
    else:
        require(p == 0, "first box fallback")
    f = np.average([b for _, b in groups[p]], weights=[s for s, _ in groups[p]], axis=0).tolist()
    if len(groups[p]) == 1:
        f = boxes[p]
    return dict(Top=boxes[0], P=boxes[p], W5=boxes[w], F=f), votes[p], votes[0], possible, votes, p, w


def compare(data, report):
    n = len(data)
    require(n == report["n"], "panel")
    counts = {}
    for k in KEYS:
        ious = [v["iou"][k] for v in data]
        require(abs(np.mean(ious)-report["iou"][k]["mean"]) < 1e-12, "mean")
        if k in ("F", "W5"):
            before = [v["iou"]["P"] for v in data]
            require(sum(a > b for a, b in zip(ious, before)) == report["iou"][k]["up"]
                    and sum(a < b for a, b in zip(ious, before)) == report["iou"][k]["down"], "direction")
    for m in MODELS:
        stats = report["models"][m]
        values = {k: np.array([v[m][k] for v in data], int) for k in KEYS}
        require(all(a.sum(axis=0).tolist() == stats["hits"][k] for k, a in values.items()), "scores")
        for k in ("F", "W5"):
            d = values[k]-values["P"]
            require(not d[:, 1].any(), "side changed")
            delta = stats["changes"][k]
            for index, key in ((0, "object"), (2, "joint")):
                for label, route in (("wrist", True), ("fallback", False), (None, None)):
                    z = [x for x, r in zip(d[:, index], data) if label is None or r["wrist"] == route]
                    t = delta[key] if label is None else delta["route"][label][key]
                    require((t["gain"], t["harm"]) == (sum(x > 0 for x in z), sum(x < 0 for x in z)),
                            "changes")
                for name, t in delta["by_noun"].items():
                    require(sum(x for x, r in zip(d[:, index], data) if r["name"] == name)
                            == t[key]["net"], "noun")
        # Fixed-side diagnostics only. Never use these reference-aware choices at inference.
        counts[m] = {k: sum(r[m]["P"][1] and r[k] for r in data)
                     for k in ("same_five", "same_any", "all_kept")}
    return counts


def main(run, pin, previous, capture, historical, out):
    report = load(run/"results.json", pin)
    require(report["code"] == digest(Path(scorer.__file__)), "version")
    seal(run/"selected", seal(run/"blind", report["pin"])["selected"])
    seal(capture, seal(previous/"replay", DINO)["capture"])
    seal(previous/"locked", LOCKED)
    seal(historical/"blind", scorer.reader.routes.OLD)
    groups = {tag: [] for tag in SIZES}
    files = [historical/"blind/choices.json", previous/"locked/decisions.json", previous/"locked/evidence.json",
             run/"selected/routes.json", run/"blind/outputs.json"]
    ids, changed = set(), []
    for d, c, r, ref, row, pred, t in zip(read(capture/"raw.jsonl"), *map(load, files),
            load(previous/"corrected/labels.json", LABELS), strict=True):
        sha = d["sha"]
        require(sha == c["sha"] == r["sha"] == ref["sha"] == row["sha"] == pred["sha"]
                and sha not in ids, "binding")
        boxes, slot, top, possible, votes, p, w = reconstruct(d, ref, c)
        require((slot, top, p, w) == (row["slot"], row["top"], row["p"], row["w"]), "selection")
        if p != w:
            changed.append((len(ids), p, w))
        ids.add(sha)
        for k, b in boxes.items():
            got = row["boxes"][k]
            require((b is None and got is None) or (b is not None and got is not None and
                    np.allclose(b, got, atol=1e-9, rtol=0)), "coordinates")
        obj = ref["obj"]
        found = [hit(b, obj) for b in d["boxes"]]
        fixed = hit(boxes["P"], obj)
        eligible = bool(slot and c["regions"]["pose"])
        x = dict(name=ref["name"], wrist=bool(slot), iou={k: overlap(b, obj) if b else 0. for k, b in boxes.items()},
                 same_five=fixed or any(found[i] for i in possible),
                 same_any=fixed or (eligible and any(g and v == slot for g, v in zip(found, votes))),
                 all_kept=any(found))
        for m in MODELS:
            x[m] = {}
            for k in KEYS:
                answer = (top if k == "Top" else slot) or r[m]["L"]
                require(answer == pred["answers"][m][k], "answer")
                a, b = hit(boxes[k], obj), answer == t["y"]
                x[m][k] = (a, b, a and b)
        groups[r["panel"]].append(x)
    diagnostic = {tag: compare(rows, report["panels"][tag]) for tag, rows in groups.items()}
    stamp = hashlib.sha256(json.dumps(changed, separators=(",", ":")).encode()).hexdigest()
    require(stamp == "a7ebf82a0e3b0e488255dc47bd7146c132aa3bf79d57d0f4ff42fb3872594229", "blind W5 audit")
    result = dict(pin=pin, images=len(ids), outputs=len(ids)*len(KEYS)*len(MODELS),
                  w5_count=len(changed), posthoc_fixed_side_bounds=diagnostic)
    dump(out, result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "pin", "previous", "capture", "historical", "out"):
        p.add_argument(k, type=str if k == "pin" else Path)
    main(**vars(p.parse_args()))
