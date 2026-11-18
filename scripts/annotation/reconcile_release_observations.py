"""Bind prior visual withdrawals and added retry observations for release assembly.

Run from the task checkout with SNAPSHOT RETRY_INPUTS HUMAN_RUN OUTPUT_DIR.
Produces a complete question-level observation index without altering source runs.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from mirrorframe.io import read_jsonl, sha256
from mirrorframe.pipeline_full import atom, jsonl


def read(path):
    return json.loads(path.read_text())


def build(snapshot, retry_inputs, human_run, out):
    summary = read(snapshot / "summary.json")
    visual = snapshot.parent / "tool_visual_review_v1"
    withdrawn = {(r["question_id"], r["observation_sha256"])
                 for batch in visual.glob("batch*.jsonl") for r in read_jsonl(batch)
                 if r["decision"] == "withdraw_observation"}
    original = read_jsonl(snapshot / "inputs_provisional.jsonl")
    added = read_jsonl(retry_inputs)
    records = {r["question_id"]: r["observation"]
               for r in read_jsonl(snapshot / "observations.jsonl")}
    api = human_run / "api_v1"
    state = read(api / "full_status.json")
    human_ids = {r["question_id"] for r in added if r["category"] == "human"}
    assert state["status"] == "complete" and state["completed"] == len(human_ids)
    assert {p.parent.name for p in (api / "items").glob("*/result.json")} == human_ids
    for row in added:
        qid = row["question_id"]
        assert qid not in records
        if qid in human_ids:
            record = read(api / "items" / qid / "result.json")
            assert record["input_identity"] == {k: row[k] for k in ("question_id", "question", "image_sha256")}
        else:
            base = Path(summary["base"]) / "items" / row["pair_id"]
            repair = Path(summary["repair"]) / "items" / row["pair_id"] / "tool.json"
            assert read(base / "annotation.json")["question"] == row["question"]
            record = read(repair if repair.exists() else base / "tool.json")
            assert record["id"] == row["pair_id"]
        records[qid] = record
    output = []
    for q in original + added:
        qid = q["question_id"]
        obs = records[qid]
        status, path = obs["status"], obs["image"]
        digest = sha256(path)
        reason = obs.get("failure")
        if status == "ok":
            assert digest == (obs.get("proposed_image_sha256") or digest)
            if (qid, digest) in withdrawn:
                status, path, reason = "unavailable", q["image"], "withdrawn_after_visual_review"
                digest = sha256(path)
        if status == "unavailable":
            assert digest == q["image_sha256"]
        assert status in ("ok", "unavailable")
        output.append(dict(question_id=qid, status=status, image=path, image_sha256=digest,
                           reason=reason, evidence_verified=False))
    assert len(output) == len(records)
    out.mkdir(parents=True, exist_ok=False)
    jsonl(out / "observations.jsonl", output)
    atom(out / "summary.json", dict(questions=len(output), outcomes=Counter(r["status"] for r in output),
         applied_withdrawals=sum(r["reason"]=="withdrawn_after_visual_review" for r in output),
         sha256=sha256(out / "observations.jsonl")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "retry_inputs", "human_run", "out"):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
