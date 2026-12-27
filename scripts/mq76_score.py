"""Evaluate sealed MQ76 masks, operator substitutions and review alternatives.

python -B scripts/mq76_score.py IN CAPTURE MQ75_DATA MQ75_FIT NEW_DIR
Local row archive, aggregate report and receipt. No refitting or image access.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq75_data import SOURCE, read, require
import mq75_fit
import mq76_capture
import mq76_geometry as geometry
from mq76_prompts import prompts
import mq76_review as review

VARIANTS = ("BB", "SS", "RR", "HH", "SH", "HS", "SR", "RS")


def check_inputs(source, capture):
    rows = prompts(source)
    ref = json.loads((source / "reference.json").read_bytes())
    seal = json.loads((capture / "seal.json").read_bytes())
    require(ref["reference"] == digest(source / "reference.npz") and ref["source"] == SOURCE
            and ref["inputs"] == seal["prompts"] == digest(source / "inputs.json")
            and seal["mask"] == digest(capture / "capture.npz")
            and seal["solo"] == digest(capture / "first_solo.npy")
            and seal["model"] == mq76_capture.PINS and seal["rows"] == len(rows)
            and seal["code"] == digest(Path(mq76_capture.__file__))
            and seal["helper"] == digest(Path(geometry.__file__)), "evidence seals")
    with np.load(source / "reference.npz", allow_pickle=False) as z:
        h, b = z["human"], z["box"]
        frame, slot, truth = z["row"].T
    with np.load(capture / "capture.npz", allow_pickle=False) as z:
        s, quality, seconds = z["mask"], z["score"], z["seconds"]
    require(s.shape == h.shape == b.shape == (42, 3, 270, 480)
            and s.dtype == h.dtype == b.dtype == bool and quality.shape == (42, 3)
            and np.isfinite(quality).all() and len(set(zip(frame, slot))) == 42, "shapes")
    independent = np.load(capture / "first_solo.npy", allow_pickle=False)
    geometry.consistency(s[0], independent, rows[0]["boxes"])
    r = np.array([[geometry.fill(m) for m in group] for group in s])
    return rows, dict(B=b, S=s, H=h, R=r), frame, slot, truth, quality, seconds, seal


def frozen(fit, data, frame, slot, truth, features):
    meta = json.loads((fit / "seal.json").read_bytes())
    require(meta["data"] == digest(data / "seal.json") and
            meta["output"] == digest(fit / "fit.npz") and
            meta["code"] == digest(Path(mq75_fit.__file__)), "logistic seal")
    x, y, group, fold = read(data)
    require(np.array_equal(truth, y[frame, slot]) and len(set(group[frame])) == 5 and
            np.allclose(features["HH"], x[frame, slot], rtol=0, atol=1e-12), "MQ75 replay")
    with np.load(fit / "fit.npz", allow_pickle=False) as a:
        j = mq75_fit.ARMS.index("B")
        w = a["weights"][j, fold[frame]]
        scores = {k: np.einsum("nd,nd->n", w, features[k][:, 1] - features[k][:, 0])
                  for k in ("SS", "HH")}
        require(np.allclose(scores["HH"], a["logits"][j, frame, slot], rtol=0, atol=1e-12),
                "out-of-fold trained scores")
    return {k: np.where(abs(v) <= 1e-10, 0, np.sign(v)) for k, v in scores.items()}, group[frame]


def overlaps(computed, human, frame):
    iou = (computed & human).sum((2, 3)) / (computed | human).sum((2, 3))
    first = np.unique(frame, return_index=True)[1]
    return {k: dict(n=a.size, mean=float(a.mean()), median=float(np.median(a)),
                    min=float(a.min())) for k, a in
            (("hand", iou[first, :2]), ("object", iou[:, 2]))}


def run(source, capture, data, fit, out):
    import cv2
    cv2.setNumThreads(1)
    rows, bank, frame, slot, y, quality, seconds, seal = check_inputs(source, capture)
    features, chosen, passed, missing = {}, {}, {}, {}
    for k in VARIANTS:
        hands, obj = k
        masks = np.concatenate([bank[hands][:, :2], bank[obj][:, 2:]], axis=1)
        results = [geometry.describe(m, row["boxes"]) for m, row in zip(masks, rows)]
        features[k], chosen[k], passed[k], missing[k] = map(np.array, zip(*results))
    logistic, people = frozen(fit, data, frame, slot, y, features)
    for k in ("HH", "SS"):
        logistic[k][missing[k]] = chosen[k][missing[k]]
    robust = review.stable(passed["SS"], [passed[t] for t in ("SR", "RS", "RR")])
    counts = {k: dict(review.aggregate(chosen[k], passed[k], y, frame),
                      missing=int(missing[k].sum())) for k in VARIANTS}
    errors = {k: chosen[k] != y for k in VARIANTS}
    false = {k: (passed[k] != 0) & errors[k] for k in VARIANTS}
    gap = features["SS"][:, 1, 3] - features["SS"][:, 0, 3]
    routes = {key: review.review(gate, chosen["SS"], y, missing["SS"], quality.min(axis=1), gap)
              for key, gate in (("radius", passed["SS"]), ("shape", robust))}
    gains = {k: review.paired(chosen["SS"], chosen[k], y, frame)
             for k in ("BB", "RR", "HH", "SH", "HS")}
    trained = {k: dict(correct=int((logistic[k] == y).sum()),
                       versus_fixed=review.paired(logistic[k], chosen[k], y, frame))
               for k in logistic}
    target = counts["SS"]
    advance = target["missing"] == 0 and all(
        gains[k]["net"] > 0 and target["false_accept"] <= counts[k]["false_accept"]
        for k in ("BB", "RR"))
    group_counts = []
    for who in np.unique(people):
        sel = people == who
        group_counts.append(dict(n=int(sel.sum()), errors={k: int(e[sel].sum()) for k, e in errors.items()},
                                 missed={k: int(e[sel].sum()) for k, e in false.items()}))
    summary = dict(queries=len(rows), frames=len(set(frame)), people=len(set(people)),
                   paired_frames=int(slot.sum()), counts=counts, SS_minus=gains, by_group=group_counts,
                   shape_screen=bool(advance), review=routes, trained=trained,
                   forced=review.crossed(errors), accepted_errors=review.crossed(false),
                   overlap={k: overlaps(bank[k], bank["H"], frame) for k in "BSR"},
                   consistency=dict(comparisons=len(seal["checks"]), max_change=max(seal["checks"])),
                   cost=dict(peak_allocated_mib=round(seal["peak_allocated_mib"], 2),
                             peak_reserved_mib=round(seal["peak_reserved_mib"], 2),
                             query_seconds=round(seal["query_seconds"], 4),
                             median_query_ms=round(1000 * float(np.median(seconds)), 3),
                             wall_after_load_s=round(seal["wall_after_load_s"], 3)))
    out.mkdir()
    np.savez_compressed(out / "rows.npz", frame=frame, slot=slot, truth=y, group=people,
                        robust=robust, gap=gap, confidence=quality.min(axis=1),
                        **{"pred_" + k: v for k, v in chosen.items()},
                        **{"pass_" + k: v for k, v in passed.items()},
                        **{"trained_" + k: v for k, v in logistic.items()})
    dump(out / "summary.json", summary)
    dump(out / "seal.json", dict(reference=digest(source / "reference.json"),
         capture=digest(capture / "seal.json"), fit=digest(fit / "seal.json"),
         score=digest(Path(__file__)), review=digest(Path(review.__file__)),
         summary=digest(out / "summary.json"), rows=digest(out / "rows.npz")))
    print("VISOR train", str((out / "summary.json").resolve()), len(rows), "queries")
    for k, values in counts.items():
        print(k, values)
    print("SS shape screen", advance, "SS vs BB net", gains["BB"]["net"], "queries")
    print(routes, trained)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "capture", "data", "fit", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
