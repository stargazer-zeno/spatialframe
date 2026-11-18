"""Freeze public-input group expansion after a sampled human-tool error.

Usage: PYTHONPATH=src python scripts/annotation/prepare_human_tool_review_expansion.py
--run TOOL_RUN --out NEW_DIR --group 8 [--group N]. Reads the frozen queue,
review plan and assistant decisions; writes image-level public questions only.
No answers, supervision, geometry or model predictions enter the expansion.
"""
import argparse
import json
from pathlib import Path

from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256


def build_rows(queue, plan, requested):
    groups = {g["group"]: g for g in plan["groups"]}
    selected = []
    for number in requested:
        group = groups[number]
        members = set(group["member_image_sha256"])
        by_image = {}
        for row in queue:
            if row["image_sha256"] not in members:
                continue
            item = by_image.setdefault(
                row["image_sha256"],
                dict(
                    group=number,
                    pair_id=row["pair_id"],
                    image=row["image"],
                    image_sha256=row["image_sha256"],
                    questions=[],
                    evidence_verified=False,
                ),
            )
            assert item["pair_id"] == row["pair_id"] and item["image"] == row["image"]
            item["questions"].append(dict(question_id=row["id"], question=row["question"]))
        assert set(by_image) == members and all(len(r["questions"]) == 2 for r in by_image.values())
        selected.extend(by_image[h] for h in group["member_image_sha256"])
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--group", type=int, action="append", required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    out = Path(args.out).resolve()
    assert not out.exists()
    plan_path = run / "review_plan.json"
    review_path = run / "visual_review_assistant.json"
    plan = json.loads(plan_path.read_text())
    review = json.loads(review_path.read_text())
    requested = sorted(set(args.group))
    assert set(requested) <= set(review.get("expansion_required_groups", []))
    queue = read_jsonl(run / "queue.jsonl")
    rows = build_rows(queue, plan, requested)
    out.mkdir(parents=True)
    core.jsonl(out / "queue.jsonl", rows)
    core.atom(
        out / "config.json",
        dict(
            created=core.now(),
            source_run=str(run),
            source_queue_sha256=sha256(run / "queue.jsonl"),
            review_plan_sha256=sha256(plan_path),
            review_decisions_sha256=sha256(review_path),
            groups=requested,
            images=len(rows),
            questions=sum(len(r["questions"]) for r in rows),
            queue_sha256=sha256(out / "queue.jsonl"),
            public_fields_only=True,
            accepted=False,
            evidence_verified=False,
            next_action="independent blind validity review after active API run exits",
        ),
    )
    print(json.dumps({"groups": requested, "images": len(rows), "questions": sum(len(r["questions"]) for r in rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
