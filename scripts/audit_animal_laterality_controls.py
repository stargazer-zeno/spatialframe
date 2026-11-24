"""Evaluate image-specific side information after both frozen animal training panels close.

Run with PILOT_RUN REPLICATION_RUN TRAIN_GOLD. Emits JSON for the 610-source
replication and separate 64-source pilot. No inference or API requests are made.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from native_semantic_evidence import semantic_axes
from score_native_gain_gate import check, load, sha, stream


SEED = 20260920
REPEATS = 2000
ORDERED_IDS = {
    "pilot64": "8d13cfcfd0b23d81d69b280eea7069caa4cd40bf9a91cb6008e8cc3417bd0488",
    "replication610": "7ab276f4bba47d46098c8ff16777d59b1aad03d21135c098d5dbfeb131639670",
}


def identities(options):
    _, sides, limbs = semantic_axes(options)
    result = [(int(s), int(l)) for s, l in zip(sides, limbs, strict=True)]
    check(set(result) == {(1, 1), (-1, 1), (1, -1), (-1, -1)} and len(result) == 4,
          "Expected four distinct anatomical options")
    return result


def describe(rows):
    """Input rows contain anatomical (side, limb) tuples, or None for an unmatched prediction."""
    n = len(rows)
    check(n > 0 and len({r["source"] for r in rows}) == n, "Use one record per source")
    fallback = np.array([r["parent"] == r["truth"] for r in rows])
    nominal, swapped = fallback.copy(), fallback.copy()
    strata = {"front": [], "hind": []}
    for i, r in enumerate(rows):
        if r["match"] is None:
            continue
        side, limb = r["match"]
        check(side in (-1, 1) and limb in (-1, 1), "Ambiguous matched anatomy")
        nominal[i] = (side, limb) == r["truth"]
        swapped[i] = (-side, limb) == r["truth"]
        strata["front" if limb == 1 else "hind"].append(i)
    diff = nominal.astype(int) - swapped.astype(int)
    rng = np.random.default_rng(SEED)
    boot = diff[rng.integers(n, size=(REPEATS, n))].mean(axis=1) * 100
    unmatched_correct = int(sum(ok for ok, r in zip(fallback, rows, strict=True) if r["match"] is None))
    rng = np.random.default_rng(SEED)
    shuffled_counts = np.full(REPEATS, unmatched_correct, dtype=int)
    exact_mean = float(unmatched_correct)
    stats = {}
    for limb_name, ix in strata.items():
        if not ix:
            stats[limb_name] = {"matched": 0, "predicted_left": 0, "predicted_right": 0}
            continue
        sides = np.array([rows[i]["match"][0] for i in ix])
        truth = np.array([rows[i]["truth"][0] for i in ix])
        limb_correct = np.array([rows[i]["match"][1] == rows[i]["truth"][1] for i in ix])
        left = int((sides == 1).sum())
        stats[limb_name] = dict(matched=len(ix), predicted_left=left, predicted_right=len(ix)-left,
                                correct_limb=int(limb_correct.sum()))
        p_left = left / len(ix)
        exact_mean += float(np.sum(limb_correct * np.where(truth == 1, p_left, 1.0-p_left)))
        for b in range(REPEATS):
            shuffled_counts[b] += int(np.count_nonzero(limb_correct & (rng.permutation(sides) == truth)))
    return dict(questions=n, sources=n, matched=sum(len(x) for x in strata.values()), strata=stats,
                parent_correct=int(fallback.sum()), nominal_correct=int(nominal.sum()),
                nominal_fixes=int((nominal & ~fallback).sum()), nominal_harms=int((~nominal & fallback).sum()),
                swapped_correct=int(swapped.sum()), nominal_minus_swapped_count=int(diff.sum()),
                nominal_minus_swapped_pp=float(diff.mean()*100),
                paired_bootstrap_95_pp=np.quantile(boot, [.025,.975]).tolist(),
                shuffle_mean_correct=float(shuffled_counts.mean()), shuffle_exact_mean_correct=exact_mean,
                shuffle_null_95_correct=np.quantile(shuffled_counts, [.025,.975]).tolist(),
                nominal_minus_shuffle_mean_pp=float((nominal.sum()-shuffled_counts.mean())/n*100),
                shuffle_one_sided_tail=float((1+np.count_nonzero(shuffled_counts>=nominal.sum()))/(REPEATS+1)))


def frozen_inputs(pilot, replication):
    state = load(replication / "status.json")
    check((state["stage"], state["status"]) == ("scored", "complete"), "Replication still incomplete")
    initial = load(pilot / "predictions_freeze.json")
    final = load(replication / "predictions_freeze.json")
    check(initial["rows"] == 64 and final["rows"] == 610, "Invalid frozen panel sizes")
    hashes = {"pilot_protocol": sha(pilot/"protocol.json"), "replication_protocol": sha(replication/"protocol.json"),
              "pilot_predictions": sha(pilot/"predictions.json"), "replication_predictions": sha(replication/"predictions.json"),
              "public_evidence": sha(replication/"public_evidence.json")}
    check(hashes["pilot_predictions"] == initial["predictions"] == final["pilot"]
          and hashes["replication_predictions"] == final["replication"] and hashes["public_evidence"] == final["public_evidence"]
          and hashes["pilot_protocol"] == initial["protocol"] and hashes["replication_protocol"] == final["protocol"],
          "Frozen predictions or public evidence changed")
    evidence = load(replication/"public_evidence.json")
    check(len(evidence) == len({r["id"] for r in evidence}) == len({r["image_sha256"] for r in evidence})
          == len({r["source_group"] for r in evidence}) == 674, "Duplicate or missing inventory")
    evidence_by_id = {r["id"]: r for r in evidence}
    validated = {}
    for tag, root, count in (("pilot64",pilot,64), ("replication610",replication,610)):
        check(sha(root/"queue.json") == load(root/"protocol.json")["queue"], "Original queue changed")
        queue = load(root/"queue.json")
        preds = load(root/"predictions.json")
        check(len(queue) == len(preds) == count, "Incomplete predictions")
        keys = [r["id"] for r in queue]
        check(hashlib.sha256("\n".join(keys).encode()).hexdigest() == ORDERED_IDS[tag]
              and keys == [r["id"] for r in evidence if r["stage"] == tag], "Panel order differs from preregistration")
        validated[tag] = []
        for q,p in zip(queue,preds,strict=True):
            k = q["id"]
            e = evidence_by_id[k]
            check(k == p["id"] and e["stage"] == tag and all(q[field] == e[field] == p[field] for field in
                  ("image_sha256","source_group")) and e["question_sha256"] == q["question_sha256"], "Panel binding mismatch")
            options = identities(q["options"])
            match = p["match"]
            check(q["parent"] == p["parent"] and e["unique_match_option"] == match
                  and p["augmented_parent"] == (p["parent"] if match is None else match), "Deployed prediction mismatch")
            check(type(p["parent"]) is int and 0 <= p["parent"] < 4, "Invalid parent")
            anatomy = None
            if match is not None:
                check(type(match) is int and 0 <= match < 4, "Invalid selected option")
                side,limb = options[match]
                name = ("left" if side == 1 else "right") + ("_front" if limb == 1 else "_hind")
                box = e["target_box"]
                check(box == q["box"] and box is not None and e["paw_centers"] == p["points"], "Geometry mismatch")
                x0,y0,x1,y1 = box
                inside = [k for k,(x,y) in e["paw_centers"].items() if x0<=x<=x1 and y0<=y<=y1]
                check(inside == [name] and e["matched_anatomy"] == name, "Anatomical match mismatch")
                anatomy = (side,limb)
            else:
                check(e["matched_anatomy"] is None, "Fallback carries an identity")
            validated[tag].append(dict(id=k, source=q["source_group"], parent=options[p["parent"]], match=anatomy, options=options))
    return validated, hashes


def audit(pilot, replication, train_gold):
    panels, hashes = frozen_inputs(pilot, replication)
    reference = load(replication/"metrics.json")
    hashes["train_gold"] = sha(train_gold)
    check(hashes["train_gold"] == reference["train_labels"], "Wrong training answers")
    gold = {r["id"]: r for r in stream(train_gold)}
    results = {}
    for name, rows in panels.items():
        for row in rows:
            label = gold[row["id"]]
            check(label["family"] == "animal4" and label["n"] == 4, "Wrong question family")
            row["truth"] = row["options"]["ABCD".index(label["answer"])]
        results[name] = describe(rows)
    rep = results["replication610"]
    previous = reference["replication"]["comparisons"]["parent"]
    check((rep["parent_correct"],rep["nominal_correct"],rep["nominal_fixes"],rep["nominal_harms"]) ==
          (previous["before"],previous["after"],previous["fix"],previous["harm"]), "Cannot reproduce primary arm")
    return dict(scope="training only; pilot and replication reported separately", seed=SEED, draws=REPEATS,
                bindings=hashes, panels=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "replication", "train_gold"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pilot,args.replication,args.train_gold), indent=2))
