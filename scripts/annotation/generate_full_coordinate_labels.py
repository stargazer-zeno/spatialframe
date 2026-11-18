"""Blindly generate and independently verify questions for questionless inventory.

Usage: prepare --plan PLAN_JSON --queue QUEUE_JSONL --out NEW_RUN; run --out RUN.
The first API pass sees only pixels and category. Its generated question is then
frozen for two independent pixel-coordinate label passes. Outputs are provisional.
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


VERIFY_PATH = Path(__file__).with_name("verify_full_coordinate_labels.py")
SPEC = importlib.util.spec_from_file_location("coordinate_verify", VERIFY_PATH)
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)


def read(path):
    return json.loads(Path(path).read_text())


def prepare(args):
    out = Path(args.out).resolve()
    assert not out.exists(), "preserve prior runs"
    plan = read(args.plan)
    assert sha256(args.queue) == plan["queue_sha256"]
    source = Path(plan["source"])
    previous = Path(plan["previous_repair"])
    status = read(previous / "labels_status.json")
    assert status["status"] == "complete"
    assert sha256(previous / "labels_status.json") == plan["completed_labels_status_sha256"]
    config = read(source / "config.json")
    env = core.load_config(core.ENV)
    assert env["VLM_MODEL"] == config["model"]
    assert env["VLM_BASE_URL"] == config["base_url"]
    rows = read_jsonl(args.queue)
    assert len(rows) == plan["queue_count"]
    assert len({row["id"] for row in rows}) == len(rows)
    allowed = {
        "id", "image", "image_sha256", "question", "options", "category",
        "width", "height", "question_origin",
    }
    assert all(set(row) <= allowed for row in rows)
    assert all(row["question"] == "" and row["question_origin"] == "no_existing_question" for row in rows)
    out.mkdir(parents=True)
    core.jsonl(out / "queue.jsonl", rows)
    files = [
        Path(__file__).resolve(),
        VERIFY_PATH.resolve(),
        Path(core.__file__).resolve(),
        Path(verify.repair.__file__).resolve(),
        Path(verify.repair.transport_module.__file__).resolve(),
    ]
    core.atom(
        out / "config.json",
        dict(
            created=core.now(),
            host=socket.gethostname(),
            source=str(source),
            previous_repair=str(previous),
            plan=str(Path(args.plan).resolve()),
            plan_sha256=sha256(args.plan),
            queue_sha256=sha256(out / "queue.jsonl"),
            model=config["model"],
            base_url=config["base_url"],
            code_bindings={str(path): sha256(path) for path in files},
            workers=4,
            question_generation=True,
            legacy_label_reuse=False,
            semantic_resolve_passes=1,
            accepted=False,
            training=False,
        ),
    )
    for path in files:
        (out / (path.name + ".snapshot")).write_bytes(path.read_bytes())
    print(out, flush=True)


def run(out):
    config = read(out / "config.json")
    env = core.load_config(core.ENV)
    assert config["model"] == env["VLM_MODEL"]
    assert config["base_url"] == env["VLM_BASE_URL"]
    for path, digest in config["code_bindings"].items():
        assert sha256(path) == digest
    assert sha256(out / "queue.jsonl") == config["queue_sha256"]
    assert sha256(config["plan"]) == config["plan_sha256"]
    rows = read_jsonl(out / "queue.jsonl")
    done = []
    pending = []
    for row in rows:
        path = out / "items" / row["id"] / "annotation.json"
        (done if path.exists() else pending).append(read(path) if path.exists() else row)
    api = verify.FreshApi(env, out)

    def write_status(state, error=None):
        core.atom(
            out / "labels_status.json",
            dict(
                status=state,
                updated=core.now(),
                total=len(rows),
                completed=len(done),
                outcomes=Counter(item["status"] for item in done),
                host=socket.gethostname(),
                pid=os.getpid(),
                error=error,
            ),
        )

    with core.exclusive(out):
        write_status("running")
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(core.annotate, api, row) for row in pending]
                for future in as_completed(futures):
                    done.append(future.result())
                    write_status("running")
        except Exception:
            api.stop.set()
            write_status("failed", traceback.format_exc())
            raise
        write_status("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    for name in ("plan", "queue", "out"):
        prepare_parser.add_argument("--" + name, required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--out", required=True)
    args = parser.parse_args()
    prepare(args) if args.command == "prepare" else run(Path(args.out).resolve())


if __name__ == "__main__":
    main()
