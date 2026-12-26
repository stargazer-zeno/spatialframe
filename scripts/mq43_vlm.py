"""MQ39 anonymous hand logits, matching the frozen MQ34 lower-limb forward.

Usage: python -B scripts/mq43_vlm.py smoke|full q4|q8 MQ16 MQ8 MQ37_RUN CAPTURE MODELS NEW
Compute node only. A complete sealed capture and one assigned GPU are required.
"""
import argparse
import json
import os
from pathlib import Path
import time

from mq8_data import digest, dump
from mq16_fit import require
from mq34_views import settings, fingerprint, MODELS
from mq34_vlm import batch, processor
from mq43_views import hands, hand_binding


def run(mode, key, base, archive, prior, capture, models, out):
    import torch
    import transformers
    start = time.monotonic()
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.device_count() == 1
            and torch.cuda.is_bf16_supported(), "select one allocated GPU")
    actual, jobs, _ = hands(base, archive, prior, capture)
    require(mode == actual and len(jobs) == (20 if mode == "smoke" else 240), "capture mismatch")
    cfg = settings(archive, key)
    require(cfg["attention"] == "sdpa" and cfg["dtype"] == "bfloat16", "precision")
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    pro = processor(models, cfg)
    requests = [(i, im, s) for i, im, specs, _ in jobs for s in specs]
    initial = hand_binding(key, archive, capture, mode)
    out.mkdir()
    dump(out/"config.json", dict(binding=initial, pid=os.getpid(),
                                  device=torch.cuda.get_device_name(), host=os.uname().nodename))
    cls = (transformers.Qwen3_5ForConditionalGeneration if key == "q4"
           else transformers.AutoModelForImageTextToText)
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    params = model.get_output_embeddings().weight[cfg["ids"]].float().detach()
    first_pass = time.monotonic()
    with torch.inference_mode(), (out/"logits.jsonl").open("x") as f:
        for offset in range(0, len(requests), 4):
            chunk = requests[offset:offset+4]
            data = batch(pro, chunk).to("cuda")
            hidden = model.model(**data, use_cache=False).last_hidden_state[:, -1].float()
            scores = hidden @ params.T
            require(scores.shape == (len(chunk), 10) and torch.isfinite(scores).all(), "bad output")
            for (i, _, spec), v in zip(chunk, scores.cpu().tolist()):
                print(json.dumps(dict(**fingerprint(i, spec), scores=v)), file=f)
            if offset % 100 == 0:
                f.flush()
                print(offset+len(chunk), len(requests), time.monotonic()-first_pass, flush=True)
    require(initial == hand_binding(key, archive, capture, mode), "code or capture changed")
    seal = dict(n=len(jobs), inputs=len(requests), inference_seconds=time.monotonic()-first_pass,
                total_seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                files={p: digest(out/p) for p in ("config.json", "logits.jsonl")})
    dump(out/"seal.json", seal)
    print(seal, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["smoke", "full"])
    cli.add_argument("key", choices=MODELS)
    for k in ("base", "archive", "prior", "capture", "models", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
