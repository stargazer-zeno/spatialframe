"""Single-GPU LoRA SFT. Semantic baseline works before evidence annotation.

Usage: python -m mirrorframe.train --help. Reads training JSONL/images and writes
a new run directory with adapter, configuration and metrics.

Evidence/state SFT is refused without human-verified training records. Tool-policy
SFT/GRPO remain gated future experiments, not aliases for this baseline trainer.
"""
import argparse
import json
import random
import time
from pathlib import Path

from .io import read_jsonl, safe_image, write_json, sha256
from .model import semantic_prompt
from .semantics import gold_relation, option_map


def make_example(row, mode):
    if row.get("split") != "train":
        raise ValueError("training requires explicit train split")
    answer = gold_relation(row)
    if mode == "semantic":
        return semantic_prompt(row["question"], set(option_map(row["options"]).values()) if "options" in row else None), {"semantic_answer": answer}
    if not row.get("evidence_verified") or not row.get("reviewer_ids") or not row.get("adjudicator_id"):
        raise ValueError("state training requires independent review provenance")
    if len(set(row["reviewer_ids"])) < 2:
        raise ValueError("two independent reviewers required")
    required = ("target_box", "owner_box", "body_identity", "frame")
    if any(row.get(k) is None for k in required):
        raise ValueError("state label missing; do not infer labels from answers")
    prompt = semantic_prompt(row["question"], set(option_map(row["options"]).values()) if "options" in row else None) + "\nAlso return state: frame, target_box, owner_box, body_identity. All coordinates are original-image pixels."
    return prompt, {"state": {k:row[k] for k in required}, "semantic_answer": answer}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/pilot_v1/gold_private.jsonl")
    parser.add_argument("--images", default="data/mirrorqa_dedup_v1/images")
    parser.add_argument("--model", default=None, help="Model path; overrides SPATIALFRAME_MODEL_DIR and project cache")
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=["semantic", "state"], default="semantic")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()
    if hasattr(args, "model"):
        from .model_paths import resolve_model_path
        args.model = str(resolve_model_path(args.model))
    if args.steps < 1:
        raise ValueError("steps must be positive")
    output = Path(args.out)
    if output.exists():
        raise ValueError("output exists; use a new run ID")
    output.mkdir(parents=True)
    from .provenance import snapshot
    run_provenance = snapshot(output, args.model)
    write_json(output / "run.json", {"arguments": vars(args), **run_provenance})
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed
    set_seed(args.seed)
    rows = [r for r in read_jsonl(args.input) if r.get("split") == "train"]
    if not rows:
        raise ValueError("no training data")
    for row in rows:
        make_example(row, args.mode)
    random.Random(args.seed).shuffle(rows)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.image_processor.max_pixels = 262144
    processor.image_processor.size["longest_edge"] = 262144
    model = AutoModelForImageTextToText.from_pretrained(args.model, local_files_only=True,
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    targets = [name for name, module in model.named_modules() if "language_model" in name
        and name.rsplit(".", 1)[-1] in {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv"}
        and isinstance(module, torch.nn.Linear)]
    if not targets:
        raise ValueError("no supported language attention projection modules")
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0,
        target_modules=targets, task_type="CAUSAL_LM"))
    model.config.use_cache = False
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    losses, started = [], time.perf_counter()
    for step in range(args.steps):
        row = rows[step % len(rows)]
        prompt, target = make_example(row, args.mode)
        image = Image.open(safe_image(args.images, row["image"])).convert("RGB")
        user = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}
        answer = {"role": "assistant", "content": [{"type": "text", "text": json.dumps(target)}]}
        prefix = processor.apply_chat_template([user], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True, return_tensors="pt")
        batch = processor.apply_chat_template([user,answer], tokenize=True, add_generation_prompt=False,
            enable_thinking=False, return_dict=True, return_tensors="pt").to(model.device)
        prefix_len = prefix["input_ids"].shape[1]
        if not torch.equal(batch["input_ids"][0,:prefix_len].cpu(), prefix["input_ids"][0]):
            raise ValueError("chat template prefix mismatch; cannot safely mask labels")
        labels = batch["input_ids"].clone()
        labels[:,:prefix_len] = -100
        if not (labels != -100).any():
            raise ValueError("empty assistant supervision")
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch, labels=labels).loss
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        print(json.dumps({"step": step+1, "loss": losses[-1], "supervised_tokens": int((labels!=-100).sum())}), flush=True)
    model.save_pretrained(output / "adapter")
    processor.save_pretrained(output / "adapter")
    write_json(output / "training.json", {"arguments": vars(args), "input_sha256": sha256(args.input),
        "train_samples": len(rows), "losses": losses, "seconds": time.perf_counter()-started,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "lora_targets": targets,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "status": "smoke_only" if args.steps <= 3 else "development_training",
        "tool_policy_trained": False, "vision_encoder_frozen": True})


if __name__ == "__main__":
    main()
