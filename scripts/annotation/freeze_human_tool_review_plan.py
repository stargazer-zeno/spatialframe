"""Freeze source-image-level visual checks for a human tool repair run.

Usage: PYTHONPATH=src python scripts/annotation/freeze_human_tool_review_plan.py
--run RUN. Reads only the frozen public queue and writes review_plan.json with
one seeded source image per consecutive group of 20, including the tail.
"""
import argparse
import json
from pathlib import Path
import random

from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256


def make_plan(rows, seed=20260920, group_size=20):
    by_image = {}
    order = []
    for row in rows:
        key = row["image_sha256"]
        if key not in by_image:
            order.append(key)
            by_image[key] = dict(
                pair_id=row["pair_id"],
                image=row["image"],
                image_sha256=key,
                question_ids=[],
            )
        item = by_image[key]
        assert item["pair_id"] == row["pair_id"] and item["image"] == row["image"]
        item["question_ids"].append(row["id"])
    assert all(len(x["question_ids"]) == 2 for x in by_image.values())
    rng = random.Random(seed)
    groups = []
    for start in range(0, len(order), group_size):
        members = order[start : start + group_size]
        sample = by_image[rng.choice(members)]
        groups.append(
            dict(
                group=len(groups) + 1,
                member_image_sha256=members,
                sample_pair_id=sample["pair_id"],
                sample_image=sample["image"],
                sample_image_sha256=sample["image_sha256"],
                sample_question_ids=sample["question_ids"],
            )
        )
    return dict(images=len(order), questions=len(rows), groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    queue = run / "queue.jsonl"
    config = json.loads((run / "config.json").read_text())
    assert sha256(queue) == config["queue_sha256"]
    plan = make_plan(read_jsonl(queue))
    plan.update(
        seed=20260920,
        group_size=20,
        queue=str(queue),
        queue_sha256=sha256(queue),
        policy="one source image per consecutive group of 20 including tail; inspect both questions; any tool/validity error expands the full image group; assistant provenance",
        accepted=False,
        evidence_verified=False,
    )
    core.atom(run / "review_plan.json", plan)
    print(json.dumps({"images": plan["images"], "questions": plan["questions"], "groups": len(plan["groups"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
