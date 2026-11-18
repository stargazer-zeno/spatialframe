"""Recover geometry for unresolved records with an existing blind semantic consensus.

Usage: prepare --overlay OVERLAY --out NEW_RUN, then run --out NEW_RUN.
Prepare selects only unresolved inventory records for which at least two valid,
independent API passes agree on the semantic answer.  Run asks the configured
third-party VLM for one fresh pixel-coordinate label without revealing that
answer.  A result becomes provisional only when its semantic answer matches the
frozen consensus and the complete label schema validates.  Outputs form a
versioned label overlay; historical runs and acceptance state are unchanged.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import json
import os
from pathlib import Path
import socket
import traceback

from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("repair", HERE / "repair_full_annotations.py")
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)

ENV = "/root/nas/spatialframe/.env"


def read(path):
    return json.loads(Path(path).read_text())


def valid_stage_values(item_dir):
    values = []
    for stage in ("label", "verify", "resolve"):
        path = item_dir / (stage + ".json")
        if not path.exists():
            continue
        record = read(path)
        value = record.get("value")
        if record.get("status") == "ok" and isinstance(value, dict) and value.get("status") == "ok":
            values.append((stage, value, sha256(path)))
    return values


def semantic_consensus(values):
    counts = Counter(value["semantic_answer"] for _, value, _ in values)
    if not counts:
        return None
    answer, support = counts.most_common(1)[0]
    return (answer, support) if support >= 2 else None


def prepare(args):
    overlay = Path(args.overlay).resolve()
    out = Path(args.out).resolve()
    assert not out.exists(), "preserve prior runs"
    summary = read(overlay / "summary.json")
    assert summary["inventory_images"] == 5837 and summary["training_started"] is False
    base = Path(summary["base"])
    data = Path(read(base / "config.json")["data"])
    inventory = {row["id"]: row for row in read_jsonl(data / "inventory.jsonl")}
    reviews = read_jsonl(overlay / "review_bindings.jsonl")
    queue = []
    for review in reviews:
        if review["annotation_status"] != "unresolved":
            continue
        annotation_path = Path(review["annotation_path"])
        prior_annotation = read(annotation_path)
        if args.include_reason_prefix and not any(str(prior_annotation.get("reason", "")).startswith(prefix) for prefix in args.include_reason_prefix):
            continue
        if prior_annotation.get("consensus_support", 0) >= 2:
            answer, support = prior_annotation["consensus_semantic"], prior_annotation["consensus_support"]
            supporting = prior_annotation["consensus_stage_bindings"]
        else:
            values = valid_stage_values(annotation_path.parent)
            consensus = semantic_consensus(values)
            if consensus is None:
                continue
            answer, support = consensus
            supporting = [dict(stage=stage, sha256=digest) for stage, value, digest in values if value["semantic_answer"] == answer]
        row = inventory[review["id"]]
        frozen_question = row["question"] or prior_annotation.get("question", "")
        assert frozen_question.strip(), "questionless records cannot enter consensus geometry"
        public = {k: row[k] for k in ("id", "image", "image_sha256", "width", "height", "category", "options")}
        public["question"] = frozen_question
        queue.append(public | {
            "consensus_semantic": answer,
            "consensus_support": support,
            "consensus_stage_bindings": supporting,
            "prior_annotation": str(annotation_path),
            "prior_annotation_sha256": sha256(annotation_path),
        })
    assert len(queue) == len({row["id"] for row in queue})
    if args.limit is not None:
        assert args.limit > 0
        queue = queue[:args.limit]
    out.mkdir(parents=True)
    core.jsonl(out / "queue.jsonl", queue)
    env = core.load_config(ENV)
    bindings = {str(Path(__file__).resolve()): sha256(__file__), str(Path(repair.__file__).resolve()): sha256(repair.__file__), str(Path(core.__file__).resolve()): sha256(core.__file__)}
    core.atom(out / "config.json", dict(
        created=core.now(), host=socket.gethostname(), source=str(base.resolve()),
        parent_overlay=str(overlay), parent_summary_sha256=sha256(overlay / "summary.json"),
        queue_sha256=sha256(out / "queue.jsonl"), queue_count=len(queue),
        model=env["VLM_MODEL"], base_url=env["VLM_BASE_URL"], workers=4,
        selection="unresolved_with_at_least_two_blind_valid_semantic_votes", limit=args.limit, include_reason_prefix=args.include_reason_prefix,
        answer_exposed_to_api=False, accepted=False, training=False,
        code_bindings=bindings,
    ))
    for path in map(Path, bindings):
        (out / (path.name + ".snapshot")).write_bytes(path.read_bytes())
    print(json.dumps(dict(out=str(out), queue=len(queue)), ensure_ascii=False), flush=True)


def run(out):
    out = out.resolve()
    cfg = read(out / "config.json")
    env = core.load_config(ENV)
    assert cfg["model"] == env["VLM_MODEL"] and cfg["base_url"] == env["VLM_BASE_URL"]
    assert sha256(out / "queue.jsonl") == cfg["queue_sha256"]
    assert sha256(Path(cfg["parent_overlay"]) / "summary.json") == cfg["parent_summary_sha256"]
    for path, digest in cfg["code_bindings"].items():
        assert sha256(path) == digest
    rows = read_jsonl(out / "queue.jsonl")
    api = repair.TransportApi(env, out)
    done, pending = [], []
    for row in rows:
        path = out / "items" / row["id"] / "annotation.json"
        (done if path.exists() else pending).append(read(path) if path.exists() else row)

    def status(state, error=None):
        core.atom(out / "labels_status.json", dict(status=state, updated=core.now(), total=len(rows), completed=len(done), outcomes=Counter(x["status"] for x in done), host=socket.gethostname(), pid=os.getpid(), error=error))

    def annotate(row):
        key = row["id"]
        assert sha256(row["image"]) == row["image_sha256"]
        _, width, height = repair.transport_image(row["image"], out / "transport_images")
        packet = {k: row[k] for k in ("id", "image", "image_sha256", "question", "options", "category")}
        prompt = core.LABEL_PROMPT.replace("All coordinates normalized 0..1000.", f"All coordinates are PIXELS of the supplied {width} by {height} image, not normalized.")
        prompt += "\n" + repair.LABEL_FIX.split("All label geometry")[0]
        prompt += f'\nReturn coordinate_space="pixel", image_size=[{width},{height}]. Every x is in [0,{width}], every y in [0,{height}]. Make a fresh visual judgment; no prior answer is supplied.'
        response = api.call(key, "consensus_geometry", packet, prompt)
        label = None
        reason = "fresh_geometry_api_failure"
        if response.get("status") == "ok":
            try:
                value = repair.label_pixels_to_normalized(response["value"], width, height)
                core.validate_label(value, packet)
                if value.get("status") == "ok" and value["semantic_answer"] == row["consensus_semantic"]:
                    label = value
                    reason = "fresh_blind_geometry_matches_frozen_semantic_consensus"
                elif value.get("status") == "ok":
                    reason = "fresh_answer_disagrees_with_frozen_consensus"
                else:
                    reason = "fresh_geometry_uncertain_or_invalid"
            except (AssertionError, KeyError, TypeError, ValueError) as exc:
                reason = "fresh_geometry_schema_failure:" + repr(exc)
        annotation = dict(id=key, status="provisional" if label else "unresolved", reason=reason, label=label, question=row["question"], evidence_verified=False, human_review=None,
                          consensus_semantic=row["consensus_semantic"], consensus_support=row["consensus_support"], consensus_stage_bindings=row["consensus_stage_bindings"], prior_annotation_sha256=row["prior_annotation_sha256"], answer_exposed_to_api=False)
        core.atom(out / "items" / key / "annotation.json", annotation)
        return annotation

    with core.exclusive(out):
        status("running")
        try:
            with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
                futures = [pool.submit(annotate, row) for row in pending]
                for future in as_completed(futures):
                    done.append(future.result())
                    status("running")
        except Exception:
            api.stop.set()
            status("failed", traceback.format_exc())
            raise
        status("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--overlay", required=True)
    prep.add_argument("--out", required=True)
    prep.add_argument("--limit", type=int)
    prep.add_argument("--include-reason-prefix", action="append", default=[])
    execute = sub.add_parser("run")
    execute.add_argument("--out", required=True)
    args = parser.parse_args()
    prepare(args) if args.command == "prepare" else run(Path(args.out))


if __name__ == "__main__":
    main()
