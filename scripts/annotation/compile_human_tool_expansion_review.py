"""Bind an assistant full-group tool review to immutable run results.

Usage: PYTHONPATH=src python scripts/annotation/compile_human_tool_expansion_review.py
--expansion EXPANSION_DIR --decisions DECISIONS.json --out REVIEW.json. Reads
public expansion rows and actual result files, validates exact coverage, and
writes hashes and outcome counts. It does not alter tool results or labels.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256


ALLOWED = {
    "view_consistent",
    "fallback_verified",
    "withdraw_observation",
    "validity_error",
}


def compile_review(expansion, decisions):
    expansion = Path(expansion).resolve()
    config = json.loads((expansion / "config.json").read_text())
    rows = read_jsonl(expansion / "queue.jsonl")
    assert sha256(expansion / "queue.jsonl") == config["queue_sha256"]
    source_run = Path(config["source_run"])
    expected = {q["question_id"]: (row, q) for row in rows for q in row["questions"]}
    assert len(expected) == config["questions"]
    decision_rows = decisions["decisions"]
    assert len(decision_rows) == len({r["question_id"] for r in decision_rows})
    assert {r["question_id"] for r in decision_rows} == set(expected)
    compiled = []
    for row in decision_rows:
        assert row["decision"] in ALLOWED and row["note"]
        parent, question = expected[row["question_id"]]
        result_path = source_run / "api_v1" / "items" / row["question_id"] / "result.json"
        result = json.loads(result_path.read_text())
        assert result["question_id"] == row["question_id"]
        assert result["input_identity"] == {
            "question_id": row["question_id"],
            "question": question["question"],
            "image_sha256": parent["image_sha256"],
        }
        assert result["status"] in ("ok", "unavailable")
        if result["status"] == "unavailable":
            assert result["image"] == parent["image"]
        observed = Path(result["image"])
        assert sha256(observed) == (result.get("proposed_image_sha256") if result["status"] == "ok" else parent["image_sha256"])
        compiled.append(
            dict(
                question_id=row["question_id"],
                pair_id=parent["pair_id"],
                image_sha256=parent["image_sha256"],
                result_status=result["status"],
                result_sha256=sha256(result_path),
                observed_image=str(observed),
                observed_image_sha256=sha256(observed),
                decision=row["decision"],
                note=row["note"],
                human_review=False,
                evidence_verified=False,
                accepted=False,
            )
        )
    return dict(
        status="complete",
        reviewed_at=decisions["reviewed_at"],
        reviewer="codex_assistant_visual_review",
        expansion=str(expansion),
        expansion_queue_sha256=config["queue_sha256"],
        groups=config["groups"],
        images=config["images"],
        questions=config["questions"],
        outcomes=Counter(x["decision"] for x in compiled),
        invalid_pairs=sorted({x["pair_id"] for x in compiled if x["decision"] == "validity_error"}),
        withdrawn_observations=sorted(x["question_id"] for x in compiled if x["decision"] == "withdraw_observation"),
        human_review=False,
        evidence_verified=False,
        accepted=False,
        records=compiled,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expansion", required=True)
    parser.add_argument("--decisions", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    decisions = json.loads(Path(args.decisions).read_text())
    report = compile_review(args.expansion, decisions)
    core.atom(args.out, report)
    print(json.dumps({k: report[k] for k in ("status", "images", "questions", "outcomes", "invalid_pairs", "withdrawn_observations")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
