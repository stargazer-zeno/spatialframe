"""Blindly review question/referent validity for expanded human-tool groups.

Usage: prepare --source EXPANSION --out RUN; run --out RUN. The API receives
only the original image and paired public questions, never answers, supervision,
prior geometry or sampled-review notes. Results are machine evidence only.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import socket
import traceback

from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256


spec = importlib.util.spec_from_file_location(
    "repair", Path(__file__).with_name("repair_full_annotations.py")
)
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)


PROMPT = """Independently check whether the supplied image supports the exact paired questions.
Do NOT answer left/right and do not infer the hidden gold label. Check only whether
the described owner, action/object and requested visible target uniquely correspond
to pixels. Preserve all qualifiers; do not silently switch to another person or part.
Return only JSON:
{"verdict":"valid|invalid|uncertain","owner_identifiable":true,
"target_identifiable":true,"paired_referent_consistent":true,
"issue":"none|owner_mismatch|action_mismatch|target_ambiguous|multiple_owners|visibility_insufficient|paired_question_mismatch|other",
"reason":"visible evidence, max 60 words"}.
Use valid only when all three booleans are true and issue is none. If the subject
description conflicts with the image, return invalid. If evidence is insufficient,
return uncertain. This is validity review, not answer annotation."""


def valid_value(value):
    if not isinstance(value, dict):
        return False
    required = {"verdict", "owner_identifiable", "target_identifiable", "paired_referent_consistent", "issue", "reason"}
    if set(value) != required or value["verdict"] not in ("valid", "invalid", "uncertain"):
        return False
    if any(type(value[k]) is not bool for k in ("owner_identifiable", "target_identifiable", "paired_referent_consistent")):
        return False
    issues = {"none", "owner_mismatch", "action_mismatch", "target_ambiguous", "multiple_owners", "visibility_insufficient", "paired_question_mismatch", "other"}
    if value["issue"] not in issues or not isinstance(value["reason"], str):
        return False
    if value["verdict"] == "valid":
        return value["issue"] == "none" and all(value[k] for k in ("owner_identifiable", "target_identifiable", "paired_referent_consistent"))
    return True


def prepare(source, out):
    source = Path(source).resolve()
    out = Path(out).resolve()
    assert not out.exists()
    source_config = json.loads((source / "config.json").read_text())
    assert sha256(source / "queue.jsonl") == source_config["queue_sha256"]
    env = core.load_config(core.ENV)
    rows = read_jsonl(source / "queue.jsonl")
    out.mkdir(parents=True)
    core.jsonl(out / "queue.jsonl", rows)
    files = [Path(__file__).resolve(), Path(repair.__file__).resolve(), Path(core.__file__).resolve()]
    core.atom(
        out / "config.json",
        dict(
            created=core.now(),
            host=socket.gethostname(),
            source=str(source),
            source_config_sha256=sha256(source / "config.json"),
            queue_sha256=sha256(out / "queue.jsonl"),
            images=len(rows),
            model=env["VLM_MODEL"],
            base_url=env["VLM_BASE_URL"],
            workers=4,
            prompt=PROMPT,
            code_bindings={str(p): sha256(p) for p in files},
            answers_exposed=False,
            prior_geometry_exposed=False,
            accepted=False,
            evidence_verified=False,
        ),
    )
    for path in files:
        (out / (path.name + ".snapshot")).write_bytes(path.read_bytes())
    print(out)


def process(api, out, row):
    assert sha256(row["image"]) == row["image_sha256"]
    text = json.dumps({"questions": row["questions"]}, ensure_ascii=False)
    packet = dict(image=row["image"], image_sha256=row["image_sha256"])
    response = api.call(row["pair_id"], "validity", packet, PROMPT, text=text)
    value = response.get("value")
    schema_valid = response.get("status") == "ok" and valid_value(value)
    result = dict(
        pair_id=row["pair_id"],
        group=row["group"],
        image=row["image"],
        image_sha256=row["image_sha256"],
        question_ids=[q["question_id"] for q in row["questions"]],
        questions_sha256=core.digest(row["questions"]),
        status=value["verdict"] if schema_valid else "technical_failure",
        value=value if schema_valid else None,
        response_sha256=sha256(out / "items" / row["pair_id"] / "validity.json"),
        evidence_verified=False,
        accepted=False,
    )
    core.atom(out / "items" / row["pair_id"] / "result.json", result)
    return result


def run(out):
    out = Path(out).resolve()
    config = json.loads((out / "config.json").read_text())
    env = core.load_config(core.ENV)
    assert env["VLM_MODEL"] == config["model"] and env["VLM_BASE_URL"] == config["base_url"]
    assert sha256(Path(config["source"]) / "config.json") == config["source_config_sha256"]
    assert sha256(out / "queue.jsonl") == config["queue_sha256"]
    for path, digest in config["code_bindings"].items():
        assert sha256(path) == digest
    rows = read_jsonl(out / "queue.jsonl")
    done = []
    pending = []
    for row in rows:
        path = out / "items" / row["pair_id"] / "result.json"
        if path.exists():
            result = json.loads(path.read_text())
            assert result["image_sha256"] == row["image_sha256"] and result["question_ids"] == [q["question_id"] for q in row["questions"]]
            done.append(result)
        else:
            pending.append(row)
    api = repair.TransportApi(env, out)

    def status(state, error=None):
        core.atom(out / "status.json", dict(status=state, updated=core.now(), total=len(rows), completed=len(done), outcomes=Counter(r["status"] for r in done), error=error, host=socket.gethostname(), pid=__import__("os").getpid()))

    with core.exclusive(out):
        status("running")
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(process, api, out, row) for row in pending]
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
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--source")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        assert args.source
        prepare(args.source, args.out)
    else:
        run(args.out)


if __name__ == "__main__":
    main()
