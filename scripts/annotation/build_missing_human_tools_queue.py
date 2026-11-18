"""Freeze the exact current missing-human-tool queue from an assembled snapshot.

Usage: --snapshot OVERLAY --out QUEUE_DIR.  Reads only public inputs and the
snapshot's missing-tool list, then writes queue.jsonl plus a hash-bound plan for
prepare_missing_human_tools.py.  No supervision, API, GPU, or historical record
is read or modified.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import socket

from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--snapshot",required=True);parser.add_argument("--out",required=True);args=parser.parse_args()
    snapshot=Path(args.snapshot).resolve();out=Path(args.out).resolve();assert not out.exists(),"preserve previous queues"
    summary=json.loads((snapshot/"summary.json").read_text());assert summary["training_started"] is False
    inputs={row["question_id"]:row for row in read_jsonl(snapshot/"inputs_provisional.jsonl")};missing=read_jsonl(snapshot/"tools_required.jsonl")
    rows=[]
    for item in missing:
        q=inputs[item["question_id"]];assert q["category"]==item["category"]=="human"
        assert all(q[key]==item[key] for key in ("question_id","pair_id","image","image_sha256","question"))
        part=q.get("part");rows.append(dict(id=q["question_id"],question_id=q["question_id"],pair_id=q["pair_id"],image=q["image"],image_sha256=q["image_sha256"],question=q["question"],options=[],category="human",part=part,width=item["width"],height=item["height"],route="face_pixel_api" if part=="head" else "limb_v3",prior_status="not_run",reason=item["reason"],evidence_verified=False))
    assert len(rows)==len({row["id"] for row in rows})==summary["missing_tool_questions"]
    out.mkdir(parents=True);core.jsonl(out/"queue.jsonl",rows)
    snapshot_bindings={str(snapshot/name):sha256(snapshot/name) for name in ("summary.json","inputs_provisional.jsonl","tools_required.jsonl")}
    core.atom(out/"plan.json",dict(status="prepared_not_run",created=core.now(),host=socket.gethostname(),queue_count=len(rows),source_images=len({row["image_sha256"] for row in rows}),routes=Counter(row["route"] for row in rows),queue_sha256=sha256(out/"queue.jsonl"),snapshot_bindings=snapshot_bindings,excluded_pending_queue_bindings={},no_pending_label_overlap=True,supervision_geometry_supplied=False,old_failures_retried=False,training=False))
    print(json.dumps(dict(out=str(out),queue=len(rows),routes=Counter(row["route"] for row in rows)),ensure_ascii=False),flush=True)


if __name__=="__main__":main()
