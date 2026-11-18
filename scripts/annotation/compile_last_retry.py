"""Compile final retry labels and a public tool queue from the frozen inventory.

Run with RETRY_RUN INVENTORY_JSONL OUTPUT_DIR. Inputs and supervision are
written separately. Known invalid pairs remain quarantined pending adjudication.
"""
import argparse
import json
from pathlib import Path

from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "inventory", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text())
    parent = Path(config["parent_overlay"])
    assert sha256(parent / "summary.json") == config["parent_summary_sha256"]
    assert sha256(args.run / "queue.jsonl") == config["queue_sha256"]
    excluded = set(json.loads((parent / "review_audit.json").read_text())["invalid_or_uncertain_pairs"])
    inventory = {r["id"]: r for r in read_jsonl(args.inventory)}
    inputs, labels, decisions = [], [], []
    for packet in read_jsonl(args.run / "queue.jsonl"):
        key = packet["id"]
        folder = args.run / "items" / key
        annotation = json.loads((folder / "annotation.json").read_text())
        source = inventory[key]
        assert annotation["id"] == key and annotation["question"] == packet["question"]
        assert sha256(source["image"]) == packet["image_sha256"] == source["image_sha256"]
        pairs = core.make_pairs(source, annotation)
        if annotation["status"] == "provisional":
            for stage in ("semantic_adjudication", "semantic_blind_verify"):
                response = json.loads((folder / (stage + ".json")).read_text())
                assert response["value"]["semantic_answer"] == annotation["label"]["semantic_answer"]
        reason = annotation["reason"]
        if key in excluded:
            reason = "prior_expanded_review_quarantine"
            pairs = []
        elif annotation["status"] == "provisional" and not pairs:
            reason = "did_not_meet_pair_compilation_requirements"
        decisions.append(dict(id=key, reason=reason, questions=len(pairs),
                              annotation_sha256=sha256(folder / "annotation.json")))
        for pair in pairs:
            answer = pair.pop("semantic_answer")
            inputs.append(pair)
            labels.append(dict(question_id=pair["question_id"], semantic_answer=answer,
                               evidence_verified=False))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("inputs", inputs), ("supervision", labels), ("dispositions", decisions)):
        core.jsonl(args.out / (name + ".jsonl"), rows)
    print(len(decisions), len(inputs), len({r["pair_id"] for r in inputs}))


if __name__ == "__main__":
    main()
