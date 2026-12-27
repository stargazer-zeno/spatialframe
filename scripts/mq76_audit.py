"""Independent MQ76 decision replay and post hoc routing diagnostics.

python -B scripts/mq76_audit.py INPUTS CAPTURE RESULTS NEW_JSON
Compare fixed choices against an alternative implementation. Export numbers only.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq75_data import require
from mq76_prompts import prompts


def allocate(scores, k):
    """Probability of referral when sorting ascending, with random cutoff ties."""
    scores = np.asarray(scores)
    require(np.isfinite(scores).all() and 0 <= k <= len(scores), "allocation")
    result = np.zeros(len(scores))
    for value in sorted(set(scores)):
        tie = scores == value
        n = int(tie.sum())
        result[tie] = min(n, k) / n
        k = max(0, k - n)
    return result


def swap(base, alternative, gold, use):
    inc = (alternative == gold) & (base != gold)
    dec = (base == gold) & (alternative != gold)
    new = np.where(use, alternative, base)
    return dict(correct=int((new == gold).sum()), gain=int((use & inc).sum()),
                harm=int((use & dec).sum()),
                uniform_gain=float(inc.sum() * use.mean()),
                uniform_harm=float(dec.sum() * use.mean()))


def project(mask):
    rr = np.flatnonzero(mask.any(axis=1))
    cc = np.flatnonzero(mask.any(axis=0))
    require(rr.size * cc.size > 0, "pilot expected nonempty masks")
    rows = np.arange(len(mask))
    cols = np.arange(mask.shape[1])
    return np.outer((rows >= rr[0]) & (rows <= rr[-1]), (cols >= cc[0]) & (cols <= cc[-1]))


def recount(hands, target, boxes):
    import cv2
    field = cv2.distanceTransform(np.logical_not(target).astype(np.uint8), cv2.DIST_L2, 3)
    small, large = [[np.count_nonzero(mask & (field <= r)) / np.count_nonzero(mask)
                     for mask in hands] for r in (3, 10)]
    mid = (np.asarray(boxes)[:, :2] + np.asarray(boxes)[:, 2:]) * .5
    margin = small[1] - small[0]
    d = np.linalg.norm(mid[:2] - mid[2], axis=1)
    choice = margin if abs(margin) > 1e-10 else (d[0] - d[1]) / 1920
    require(abs(choice) > 1e-10, "pilot tie")
    j = int(choice > 0)
    clearance = small[j] - large[1-j]
    return 2*j-1, clearance, margin, sum(a > 0 for a in small)


def audit(source, capture, results, out):
    import cv2
    cv2.setNumThreads(1)
    rows = prompts(source)
    summary = json.loads((results / "summary.json").read_bytes())
    seal = json.loads((results / "seal.json").read_bytes())
    require(seal["summary"] == digest(results / "summary.json") and
            seal["rows"] == digest(results / "rows.npz") and
            seal["capture"] == digest(capture / "seal.json") and
            seal["reference"] == digest(source / "reference.json"), "report seal")
    with np.load(results / "rows.npz") as data:
        z = dict(data)
    with np.load(capture / "capture.npz") as data:
        pred, conf = data["mask"], data["score"]
    with np.load(source / "reference.npz") as data:
        frame, slot, truth = data["row"].T
        human, box = data["human"], data["box"]
    masks = dict(S=pred, H=human, B=box, R=np.array([[project(v) for v in a] for a in pred]))
    require(np.array_equal(z["frame"], frame) and np.array_equal(z["truth"], truth)
            and np.array_equal(z["slot"], slot), "row order")
    groups = np.unique(z["group"])
    count = Counter(frame)
    require(len(count) == 27 and Counter(count.values()) == {1: 12, 2: 15}, "frame counts")
    safe, answer, measurements = {}, {}, {}
    for k, values in summary["counts"].items():
        m = [recount(masks[k[0]][i, :2], masks[k[1]][i, 2], r["boxes"])
             for i, r in enumerate(rows)]
        guess, clearance, margin, one = map(np.asarray, zip(*m))
        accept = np.where(clearance > 1e-10, guess, 0)
        require(np.array_equal(guess, z["pred_" + k]) and np.array_equal(accept, z["pass_" + k]),
                "decision mismatch")
        right = guess == truth
        ok = Counter(frame[right])
        require(sum(ok.values()) == values["correct"] and
                sum(n == 2 for n in ok.values()) == values["both"] and
                sum(n for f, n in ok.items() if count[f] == 1) == values["single"] and
                int(np.count_nonzero(accept)) == values["accepted"] and
                int(np.count_nonzero(accept[~right])) == values["false_accept"], "counts")
        for who, g in zip(groups, summary["by_group"]):
            sel = (z["group"] == who) & ~right
            require(int(sel.sum()) == g["errors"][k] and
                    np.count_nonzero(accept[sel]) == g["missed"][k], "group mismatch")
        safe[k], answer[k], measurements[k] = accept, guess, (clearance, margin, one)
    base = answer["SS"]
    errors = base != truth
    defer = {"radius": safe["SS"] == 0,
             "shape": np.logical_or.reduce([safe[k] != base for k in ("SS", "SR", "RS", "RR")])}
    require(np.array_equal(~defer["shape"], z["robust"] != 0) and
            np.allclose(measurements["SS"][1], z["gap"]), "routing mismatch")
    trained = z["trained_SS"]
    clearance, gap, support = measurements["SS"]
    one = support == 1
    ranking = dict(clearance=clearance, object_score=conf[:, 2], support=one.astype(int),
                   agreement=(base == trained).astype(int), confidence=conf.min(axis=1),
                   gap=abs(gap), random=np.zeros(len(truth)))
    reviews = {}
    for name, use in defer.items():
        k = int(use.sum())
        record = summary["review"][name]
        scores = {key: float(allocate(v, k) @ errors) for key, v in ranking.items()}
        require(k == record["k"] and int(errors[use].sum()) == record["found"] and
                all(abs(scores[t] - v) < 1e-10 for t, v in record["controls"].items()), "ranking")
        sensitivity = []
        for who in groups:
            sel = z["group"] != who
            cap = int(use[sel].sum())
            found = int((errors & use & sel).sum())
            other = float(allocate(clearance[sel], cap) @ errors[sel])
            sensitivity.append(dict(k=cap, found=found, clearance=other, net=found-other))
        reviews[name] = dict(k=k, expected_found=scores, leave_one_out=sensitivity,
                             trained=swap(base, trained, truth, use),
                             human_object=swap(base, answer["SH"], truth, use))
    details = []
    for i in np.flatnonzero(errors):
        obj, ref = pred[i, 2], human[i, 2]
        details.append(dict(object_iou=round(float((obj & ref).sum() / (obj | ref).sum()), 4),
                            signed_fraction_gap={key: round(float(truth[i] * val[1][i]), 5)
                                                 for key, val in measurements.items()},
                            correct={key: bool(ans[i] == truth[i]) for key, ans in answer.items()},
                            trained_correct=bool(trained[i] == truth[i]),
                            review={k: bool(use[i]) for k, use in defer.items()}))
    details.sort(key=lambda v: v["object_iou"])
    print("Verified", len(answer) * len(truth), "choices, training errors", len(details))
    print(reviews)
    by_support = {str(j): dict(n=int((support == j).sum()),
                               errors=int(((support == j) & errors).sum()),
                               deferred=int(((support == j) & defer["shape"]).sum()))
                  for j in range(3)}
    dump(out, dict(reviews=reviews, failure_cases=details, hands_near_target=by_support))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("source", "capture", "results", "out"):
        parser.add_argument(item, type=Path)
    audit(**vars(parser.parse_args()))
