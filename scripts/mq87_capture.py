"""MQ87 balanced source capture, no fitting or QA keys.

python -B scripts/mq87_capture.py q4|q8 MQ8 MODELS MQ84 POSE NEW POSE_SHA256
Select one verified idle GPU by UUID. Run each model in a new process.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from mq8_data import digest, dump
from mq34_vlm import settings, processor
from mq53_vision import guard, MIB, RESERVE, CAP
from mq57_capture import batch
from mq77_inputs import MODELS, seal, load
from mq77_policy import require
from mq84_views import requests
from mq85_views import history
from mq87_views import PLAN, PRIOR, assemble, render, rotation, replay_rows
import mq87_views


def binding(pin):
    return dict(plan=PLAN, source=PRIOR, pose=pin, code=digest(Path(__file__)),
                views=digest(Path(mq87_views.__file__)))


def run(key, bank, models, previous, pose, out, pin):
    import torch
    import transformers
    started = time.monotonic()
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
            and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "GPU")
    initial = binding(pin)
    rows = assemble(pose, pin)
    pilots = replay_rows(previous)
    old = history(previous, key)
    cfg = settings(bank, key)
    require(cfg["attention"] == "sdpa" and cfg["dtype"] == "bfloat16", "precision")
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    pro = processor(models, cfg)
    free = guard(torch, CAP[key]+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP[key]*MIB/torch.cuda.mem_get_info()[1], 0)
    out.mkdir()
    dump(out/"config.json", dict(key=key, initial=initial, free=free, cap=CAP[key],
        device=torch.cuda.get_device_name(), uuid=os.environ["CUDA_VISIBLE_DEVICES"],
        host=os.uname().nodename, pid=os.getpid(), batch_size=2,
        **{k: cfg[k] for k in ("model", "revision", "seed", "ids", "pixels", "torch",
                               "transformers", "python", "cuda", "attention", "dtype")}))
    cls = (transformers.Qwen3_5ForConditionalGeneration if key == "q4"
           else transformers.AutoModelForImageTextToText)
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    params = model.get_output_embeddings().weight[cfg["ids"]].float().detach()
    print("ready", key, os.getpid(), guard(torch, RESERVE), flush=True)

    def forward(pack):
        remaining = guard(torch, RESERVE)
        count = pack["attention_mask"].sum(1).tolist()
        require(pack["attention_mask"][:, -1].all(), "padding")
        begin = time.monotonic()
        h = model.model(**pack.to("cuda"), use_cache=False).last_hidden_state[:, -1].float()
        scores = (h @ params.T).cpu()
        torch.cuda.synchronize()
        duration = time.monotonic()-begin
        require(scores.shape == (len(count), 10) and torch.isfinite(scores).all(), "logits")
        return dict(scores=scores.tolist(), tokens=count, seconds=duration,
                    free=min(remaining, guard(torch, RESERVE)))

    def observe(i, row):
        views, stamps = render(row)
        results = {}
        lengths = set()
        pixels = None
        for k in rotation(i, row["state"] == 3):
            pack = batch(pro, views[k])
            if k != "D":
                if pixels is None:
                    pixels = pack["pixel_values"]
                require(torch.equal(pack["pixel_values"], pixels), "pixels")
            scores = forward(pack)
            l, r = scores["tokens"]
            require(l == r, "paired length")
            if k in ("N", "R", "E"):
                lengths.add(l)
            results[k] = scores
        require(len(lengths) < 2, "matched budget")
        return dict(i=i, stamps=stamps, arms=results)

    count = 0
    with torch.inference_mode():
        with (out/"pilot.jsonl").open("x") as f:
            for i, row in enumerate(pilots):
                samples, stamps = requests(row)
                require(stamps == row["stamps"], "pilot inputs")
                got = {}
                for k in ("N", "E", "L"):
                    got[k] = rec = forward(batch(pro, samples[k]))
                    ref = old[i]["arms"][k]
                    np.testing.assert_array_equal(rec["scores"], ref["scores"])
                    require(rec["tokens"] == ref["tokens"], "pilot length")
                print(json.dumps(dict(i=i, arms=got), allow_nan=False), file=f, flush=True)
        print("pilot matched", key, time.monotonic()-started, flush=True)
        main = time.monotonic()
        with (out/"scores.jsonl").open("x") as f:
            for i, row in enumerate(rows):
                rec = observe(i, row)
                count += 2*len(rec["arms"])
                print(json.dumps(rec, allow_nan=False), file=f, flush=True)
                if (i+1) % 10 == 0 or i+1 == len(rows):
                    print(key, i+1, len(rows), count, time.monotonic()-main, guard(torch, RESERVE), flush=True)
        elapsed = time.monotonic()-main
    require(binding(pin) == initial, "code changed")
    seal(pose, pin)
    dump(out/"seal.json", dict(inputs=count, preflight=24, seconds=elapsed,
         total_seconds=time.monotonic()-started, peak_bytes=torch.cuda.max_memory_allocated(),
         files={f.name: digest(f) for f in out.iterdir()}))
    print("complete", key, digest(out/"seal.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("paths", nargs=5, type=Path)
    parser.add_argument("pin")
    args = parser.parse_args()
    run(args.model, *args.paths, args.pin)
