"""Recount local model forwards and input tokens for completed GRPO/CE work.

Run `interactive_grpo_cost.py RUN smoke|full` on CPU. Read matched training
traces, public images, and sealed evaluation manifests. Write RUN/cost/MODE.json.
"""
from collections import Counter
from pathlib import Path
import sys

from PIL import Image
from transformers import AutoProcessor

from interactive_grpo_train import base, put, view


def state_counts(trace):
    """One route score and one answer score for each distinct sampled path."""
    states = Counter(route=1)
    for move in set(trace["moves"]):
        state = "marked" if move and trace["available"] else "direct"
        states[state] += 1
    return states


def input_lengths(processor, row, state):
    public = view(row, state)
    with Image.open(public["image"]) as source:
        image = source.convert("RGB")
    if public.get("crop"):
        image = image.crop(public["crop"])
    text = "\n".join([public["question"], *public["options"], "Answer with the option letter only."])
    message = dict(role="user", content=[dict(type="image", image=image), dict(type="text", text=text)])
    batch = processor.apply_chat_template([message], tokenize=True, add_generation_prompt=True,
                                          enable_thinking=False, return_dict=True, return_tensors="pt")
    visual = int(batch["image_grid_thw"].prod(dim=-1).sum()) // processor.image_processor.merge_size**2
    return int(batch["input_ids"].numel()), visual


def tally(states, items, processor, lengths):
    total = Counter()
    for key, visits in states.items():
        qid, state = key
        if key not in lengths:
            lengths[key] = input_lengths(processor, items[qid], state)
        tokens, visual = lengths[key]
        total[state + "_forwards"] += visits
        total["forwards"] += visits
        total["input_tokens"] += visits * tokens
        total["visual_input_tokens"] += visits * visual
    return dict(total)


def recount(run, smoke=False):
    audit = run / ("smoke_verified.json" if smoke else "training_freeze.json")
    verified = base.load(audit)
    assert verified["protocol"] == base.sha(run / "protocol.json")
    cfg = base.load(Path("reports/native_sft_val_v1/protocol.json"))
    assert cfg["base"] == base.load(run / "protocol.json")["base"]
    processor = AutoProcessor.from_pretrained(cfg["base"], local_files_only=True)
    processor.image_processor.max_pixels = cfg["max_pixels"]
    processor.image_processor.size["longest_edge"] = cfg["max_pixels"]
    train = {r["id"]: r for r in base.load(run / "train.json")}
    lengths = {}
    seeds = {}
    seen = set()
    for seed, result in verified["results"].items():
        steps = run / (("smoke_" if smoke else "") + seed) / "grpo" / "steps"
        sampling, updating = Counter(), Counter()
        requests = trajectories = 0
        for filename in sorted(steps.glob("*.json")):
            batch = base.load(filename)
            for row in batch["trace"]:
                qid = row["id"]
                seen.add(qid)
                requests += sum(row["moves"])
                trajectories += len(row["moves"])
                for state, visits in state_counts(row).items():
                    sampling[qid, state] += visits
                    updating[qid, state] += visits * len(batch["updates"])
        assert trajectories == result["trajectories"]
        assert len({q for q, state in sampling}) == result["arms"]["grpo"]["questions"]
        seeds[seed] = dict(grpo=tally(sampling + updating, train, processor, lengths),
                           ce=tally(updating, train, processor, lengths),
                           grpo_rollouts=trajectories, sampled_requests=requests)
    reference = Counter({(q, state): 1 for q in seen for state in
                         (("route", "direct", "marked") if train[q]["observation"] else ("route", "direct"))})
    costs = dict(audit=base.sha(audit), seeds=seeds, new_tool_executions=0, new_api_calls=0,
                 reference=tally(reference, train, processor, lengths))
    if not smoke:
        assert costs["reference"]["forwards"] == base.load(run / "reference_index.json")["state_scores"]
        lock = base.load(run / "eval_lock.json")
        costs["evaluation"] = {}
        for split, digest in lock["inputs"].items():
            root = run / "eval" / split
            assert (root / "seal.json").is_file() and base.sha(run / (split + ".json")) == digest
            rows = {x["id"]: x for x in base.load(run / (split + ".json"))}
            queried = set(base.load(root / "requested.json"))
            marked = {q for q in queried if rows[q]["observation"]}
            for tag in lock["weights"]:
                assert {p.stem for p in (root / tag / "pre").glob("*.json")} == set(rows)
                assert {p.stem for p in (root / tag / "post").glob("*.json")} == marked
            per_model = Counter({(q, state): 1 for q in rows for state in ("route", "direct")})
            per_model.update((q, "marked") for q in marked)
            models = len(lock["weights"])
            once = tally(per_model, rows, processor, {})
            costs["evaluation"][split] = dict(models=models, requested_union=len(queried),
                available_union=len(marked), per_model=once, all_models={k: v * models for k, v in once.items()})
    costs["reporter_sha256"] = base.sha(Path(__file__))
    put(run / "cost" / ("smoke.json" if smoke else "full.json"), costs)
    return costs


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in {"smoke", "full"}:
        raise SystemExit("Usage: interactive_grpo_cost.py RUN smoke|full")
    recount(Path(sys.argv[1]), sys.argv[2] == "smoke")
