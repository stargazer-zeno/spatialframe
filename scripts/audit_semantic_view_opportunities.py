"""Measure residual training errors addressable by selecting among real frozen readouts.

Usage: audit_semantic_view_opportunities.py SEMANTIC_RUN SCORE_RUN TRAIN_GOLD.
Outputs training-only counts to stdout. A gold-aware union is an oracle ceiling for
switching between listed answers. It is never used to make a deployable prediction.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from mirrorframe import native_gain_gate as gate
from native_semantic_evidence import choose, text_body
import score_native_gain_gate as scoring


def semantic_winner(rotation, view):
    scores = rotation[view]
    slot = scores.index(max(scores))
    return rotation["original_slot"][slot]


def audit(run, views, gold_file):
    head = scoring.load(run / "RL_20261125/head.json")
    binding = head["inputs"]
    files = {"train_inputs": run / "train_inputs.json", "gold": gold_file,
             "score_protocol": views / "protocol.json", "public_manifest": views / "train_input.json"}
    hashes = {key: scoring.sha(path) for key, path in files.items()}
    scoring.check(hashes["train_inputs"] == binding["train_inputs"] and hashes["gold"] == binding["gold"],
                  "Training data differ from the actual answer head")
    score_protocol = scoring.load(files["score_protocol"])
    scoring.check(hashes["public_manifest"] == score_protocol["source_sha"]["train"], "Wrong score inputs")
    gold = scoring.by_id(scoring.stream(gold_file))
    public = scoring.by_id(scoring.load(files["public_manifest"]))
    rows = scoring.load(files["train_inputs"])
    scoring.check(len(rows) == len(public) == len(gold) == len({r["id"] for r in rows}) == 2247
                  and set(public) == set(gold), "Incomplete or mixed training records")
    out = defaultdict(Counter)
    seq = hashlib.sha256()
    for row in rows:
        key = row["id"]
        item = public[key]
        answer = gold[key]
        label = "ABCD".index(answer["answer"])
        saved = scoring.load(views / "scores" / "train" / (key + ".json"))
        scoring.check_saved(item, saved, hashes["score_protocol"])
        seq.update((key + saved["rotations_sha256"] + "\n").encode())
        rotations = saved["rotations"]
        names = [text_body(option) for option in item["options"]]
        raw_orders = [semantic_winner(r, "direct") for r in rotations]
        raw = gate.public_raw_choice(gate.rotations([r["direct"] for r in rotations]), names)
        parent = row["parent"]
        scoring.check(raw == row["direct"] and raw_orders[0] == row["single"]
                      and choose(row["base_logits"], item["options"]) == parent, "Readouts changed")
        has_mark = row["request"] and row["available"]
        scoring.check(all(bool(feat[13]) == has_mark for feat in row["features"]), "Undeployed marked view")
        marked, marked_orders = raw, []
        if has_mark:
            scoring.check(saved["available"], "No real observation")
            marked = gate.public_raw_choice(gate.rotations([r["marked"] for r in rotations]), names)
            marked_orders = [semantic_winner(r, "marked") for r in rotations]
        pooled = {raw, marked}
        original = pooled.union([raw_orders[0]])
        any_raw = pooled.union(raw_orders)
        any_available = any_raw.union(marked_orders)
        counts = dict(questions=1, parent_errors=int(parent != label), actual_marked=int(has_mark))
        for name, choices in (("pooled", pooled), ("plus_original_order", original),
                              ("plus_all_raw_orders", any_raw), ("plus_all_available_orders", any_available)):
            counts[name + "_oracle_fixes"] = int(parent != label and label in choices)
        for name, pred in (("direct", raw), ("marked_or_raw", marked), ("original_order", raw_orders[0])):
            counts[name + "_switch_fixes"] = int(parent != label and pred == label)
            counts[name + "_switch_harms"] = int(parent == label and pred != label)
        for group in ("all", answer["family"]):
            out[group].update(counts)
    scoring.check(seq.hexdigest() == binding["upstream_scores"], "Score digest differs from head training")
    return dict(scope="descriptive, training only; previous tool, before blind animal pose",
                ceiling="per-question gold-aware selection within the stated action set only",
                bindings=dict(**hashes, score_sequence=seq.hexdigest()), counts=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("semantic_run", "score_run", "train_gold"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.semantic_run, args.score_run, args.train_gold), indent=2))
