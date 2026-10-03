"""Project CLI for data, annotation, inference and scoring.

Usage: python -m mirrorframe.cli --help; each subcommand documents its I/O.
Model paths resolve via --model, SPATIALFRAME_MODEL_DIR, then project cache.
"""
import argparse
import json
import platform
import time
from pathlib import Path

from .io import read_jsonl, write_json, write_jsonl, safe_image, sha256


def main():
    parser = argparse.ArgumentParser(prog="mirrorframe")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--data", default="data/mirrorqa_dedup_v1")
    p.add_argument("--out", default="artifacts/audit")
    p = sub.add_parser("pilot")
    p.add_argument("--data", default="data/mirrorqa_dedup_v1")
    p.add_argument("--manifest", default="artifacts/audit/manifest.jsonl")
    p.add_argument("--out", default="data/pilot_v1")
    p = sub.add_parser("annotation-ui")
    p.add_argument("--packet", default="data/pilot_v1/blind_packet.jsonl")
    p.add_argument("--images", default="data/mirrorqa_dedup_v1/images")
    p.add_argument("--out", default="artifacts/annotation")
    p = sub.add_parser("review")
    p.add_argument("--packet", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("export-pairs")
    p.add_argument("--adjudicated", required=True)
    p.add_argument("--selection", default="data/pilot_v1/selection.jsonl")
    p.add_argument("--out", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--gold", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("infer")
    p.add_argument("--input", default="data/pilot_v1/gold_private.jsonl")
    p.add_argument("--images", default="data/mirrorqa_dedup_v1/images")
    p.add_argument("--model", default=None, help="Model path; overrides SPATIALFRAME_MODEL_DIR and project cache")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--split", choices=["train", "dev"])
    p.add_argument("--mode", choices=["semantic", "agent", "agent-no-tools"], default="semantic")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--adapter")
    args = parser.parse_args()
    if hasattr(args, "model"):
        from .model_paths import resolve_model_path
        args.model = str(resolve_model_path(args.model))
    if args.command == "audit":
        from .data import audit
        result = audit(args.data, args.out)
    elif args.command == "pilot":
        from .data import make_pilot
        result = make_pilot(args.data, args.manifest, args.out)
    elif args.command == "annotation-ui":
        from .annotation_ui import build_ui
        result = build_ui(args.packet, args.images, args.out)
    elif args.command == "review":
        from .annotations import review_annotations
        result = review_annotations(args.packet, args.a, args.b, args.out)
    elif args.command == "export-pairs":
        from .annotations import export_pairs
        result = export_pairs(args.adjudicated, args.selection, args.out)
    elif args.command == "evaluate":
        from .evaluate import evaluate
        gold, predictions = read_jsonl(args.gold), read_jsonl(args.predictions)
        result = evaluate(gold, predictions)
        from .diagnostics import summarize
        result["diagnostics"] = summarize(gold, predictions)
        write_json(args.out, result)
    elif args.command == "infer":
        from .model import HFPolicy, semantic_prompt, parse_json_response
        from .semantics import canonical, project_option, option_map
        from .agent import run_agent
        output = Path(args.out)
        if output.exists():
            raise ValueError("run directory already exists; use a new run ID")
        output.mkdir(parents=True)
        rows = read_jsonl(args.input)
        if args.split:
            rows = [r for r in rows if r["split"] == args.split]
        if args.limit:
            rows = rows[:args.limit]
        if not rows:
            raise ValueError("no inference samples")
        if any(row.get("split") not in ("train", "dev") for row in rows):
            raise ValueError("development runner only accepts explicit train/dev records; final requires a frozen P5 protocol")
        write_jsonl(output / "evaluation_gold.jsonl", rows)
        import importlib.metadata as metadata
        write_json(output / "run.json", {"arguments": vars(args), "input_sha256": sha256(args.input),
            "python": platform.python_version(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "packages": {k: metadata.version(k) for k in ["torch", "transformers", "Pillow"]},
            "note": "pilot development run; not an independent final evaluation",
            **__import__("mirrorframe.provenance", fromlist=["snapshot"]).snapshot(output, args.model)})
        policy = HFPolicy(args.model, args.max_new_tokens, adapter=args.adapter)
        predictions = []
        for i, row in enumerate(rows):
            path = safe_image(args.images, row["image"])
            if args.mode == "semantic":
                prompt = semantic_prompt(row["question"], set(option_map(row["options"]).values()))
                generation = policy.generate([path], prompt)
                generation["prompt"] = prompt
                reason = None
                try:
                    relation = canonical(parse_json_response(generation["text"])["semantic_answer"])
                    letter = project_option(relation, row["options"])
                except (ValueError, KeyError, TypeError) as exc:
                    relation, letter, reason = "unknown", None, "invalid_response: " + str(exc)
                prediction = {"semantic_answer": relation, "option": letter, "reason": reason, "tool_calls": 0, **generation}
            else:
                prediction = run_agent(policy, path, row["question"], row["options"], output / f"views_{i:04d}", tools_enabled=args.mode == "agent")
            predictions.append({"sample_id": row["sample_id"], **prediction})
            write_jsonl(output / "predictions.jsonl", predictions)
            print(json.dumps({"completed": i+1, "total": len(rows)}), flush=True)
        from .evaluate import evaluate
        result = evaluate(rows, predictions)
        from .diagnostics import summarize
        result["diagnostics"] = summarize(rows, predictions)
        write_json(output / "metrics.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
