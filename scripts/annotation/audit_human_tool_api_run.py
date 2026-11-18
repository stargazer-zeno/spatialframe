"""Audit a completed missing-human-tool API run against its frozen queue.

Usage: PYTHONPATH=src python scripts/annotation/audit_human_tool_api_run.py
--run RUN. Reads queue/config/results and writes completion_audit.json. It does
not call models, alter results, accept labels, or hide unavailable outcomes.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256


def validate_result(row, result):
    expected = dict(
        question_id=row["id"],
        question=row["question"],
        image_sha256=row["image_sha256"],
    )
    assert result["question_id"] == row["id"]
    assert result["input_identity"] == expected
    assert result["status"] in ("ok", "unavailable")
    assert result.get("evidence_verified") is False
    assert sha256(row["image"]) == row["image_sha256"]
    if result["status"] == "ok":
        assert result["image"] == result["proposed_image"]
        assert sha256(result["image"]) == result["proposed_image_sha256"]
        assert result.get("failure") is None
    else:
        assert result["image"] == row["image"]
        assert result.get("failure")


def audit(run):
    run = Path(run).resolve()
    api = run / "api_v1"
    parent_config = json.loads((run / "config.json").read_text())
    config = json.loads((api / "config.json").read_text())
    status = json.loads((api / "full_status.json").read_text())
    assert status["status"] == "complete" and status["scope"] == "full"
    assert sha256(run / "queue.jsonl") == parent_config["queue_sha256"]
    assert sha256(api / "queue.jsonl") == config["queue_sha256"]
    rows = read_jsonl(api / "queue.jsonl")
    assert len(rows) == len({r["id"] for r in rows}) == status["total"] == status["completed"]
    expected = {r["id"]: r for r in rows}
    paths = list((api / "items").glob("*/result.json"))
    assert {p.parent.name for p in paths} == set(expected)
    results = []
    for path in paths:
        result = json.loads(path.read_text())
        validate_result(expected[path.parent.name], result)
        results.append(result)
    outcomes = Counter(r["status"] for r in results)
    assert dict(outcomes) == status["outcomes"]
    report = dict(
        status="passed",
        questions=len(rows),
        unique_source_images=len({r["image_sha256"] for r in rows}),
        routes=Counter(r["route"] for r in rows),
        outcomes=outcomes,
        failures=Counter(r.get("failure") for r in results if r["status"] == "unavailable"),
        geometry_origins=Counter(r.get("geometry_origin") for r in results),
        queue_sha256=config["queue_sha256"],
        result_files=len(paths),
        accepted=False,
        evidence_verified=False,
        checks=[
            "terminal_full_status",
            "exact_result_set",
            "question_image_identity",
            "source_image_hash",
            "successful_render_hash",
            "unavailable_falls_back_to_source",
            "status_counts_match",
        ],
    )
    core.atom(run / "completion_audit.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.run), ensure_ascii=False))


if __name__ == "__main__":
    main()
