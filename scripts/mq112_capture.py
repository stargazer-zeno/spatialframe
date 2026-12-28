"""Capture frozen neutral, geometric and randomized views on one idle GPU, without training answers.

python -B scripts/mq112_capture.py q4|q8 MQ8 MODELS VIEWS PIN NEW
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from mq8_data import digest, dump
from mq34_vlm import processor, settings
from mq53_vision import MIB, CAP, RESERVE, guard
from mq57_capture import batch
from mq77_inputs import load, seal
from mq77_policy import require
from mq84_views import requests
from mq111_capture import stamp
import mq112_inputs as design

ARMS = design.ARMS


def rotate(i, enabled=True):
    if not enabled:
        return ("B",)
    j = i % len(ARMS)
    return ARMS[j:]+ARMS[:j]


def render(base, target, moves):
    """Exact integer translation applied to both colors, without resampling."""
    h, w = target.shape
    y, x = np.nonzero(target)
    require(set(moves) == set(ARMS[1:]) and len(y) > 0, "arms")
    views = {"B": base}
    left, right = [np.asarray(im) for im, _ in base]
    rings = np.any(left != right, axis=2)
    for k, item in moves.items():
        xx, yy = x+item["dx"], y+item["dy"]
        require(0 <= xx.min() <= xx.max() < w and 0 <= yy.min() <= yy.max() < h, "crop")
        require(not (rings[yy, xx] | target[yy, xx]).any(), "collision")
        views[k] = []
        for im, text in base:
            pixels = np.array(im)
            pixels[yy, xx] = 128
            views[k].append((Image.fromarray(pixels), text))
    return views


def inputs(data, pin):
    info = seal(data, pin)
    require(info["code"] == digest(Path(design.__file__)) and
            info["protocol"] == digest(design.PLAN), "layout version")
    binary = (data/"targets.bin").read_bytes()
    offset = 0
    for row in load(data/"views.json"):
        images, stamps = requests(row)
        require(row["stamps"] == stamps["N"], "base")
        views = {"B": images["N"]}
        if "moves" in row:
            w, h = row["im"]["size"]
            n = (w*h+7)//8
            t = np.unpackbits(np.frombuffer(binary, np.uint8, n, offset), count=w*h).reshape(h, w)
            offset += n
            require(int(t.sum()) == row["area"], "area")
            views = render(images["N"], t.astype(bool), row["moves"])
        yield row["i"], views
    require(offset == len(binary), "unused masks")


def run(key, bank, models, data, pin, out):
    import torch
    import transformers
    start = time.monotonic()
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
            and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "single GPU")
    cfg = settings(bank, key)
    require(cfg["attention"] == "sdpa" and cfg["dtype"] == "bfloat16", "precision")
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    pro = processor(models, cfg)
    free = guard(torch, CAP[key]+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP[key]*MIB/torch.cuda.mem_get_info()[1], 0)
    out.mkdir()
    dump(out/"config.json", dict(key=key, free=free, cap=CAP[key], device=torch.cuda.get_device_name(),
         uuid=os.environ["CUDA_VISIBLE_DEVICES"], pid=os.getpid(), host=os.uname().nodename, batch=2,
         **{k: cfg[k] for k in ("model", "revision", "seed", "ids", "pixels", "torch",
                                "transformers", "python", "cuda", "attention", "dtype")}))
    print(key, "loading", os.getpid(), flush=True)
    cls = transformers.Qwen3_5ForConditionalGeneration if key == "q4" else transformers.AutoModelForImageTextToText
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    params = model.get_output_embeddings().weight[cfg["ids"]].float().detach()
    torch.cuda.synchronize()
    ready = time.monotonic()
    print(key, "ready", round(ready-start, 2), flush=True)

    def forward(items):
        guard(torch, RESERVE)
        pack = batch(pro, items)
        lengths = pack["attention_mask"].sum(1).tolist()
        require(lengths[0] == lengths[1] > 0 and pack["attention_mask"][:, -1].all(), "padding")
        s = time.monotonic()
        h = model.model(**pack.to("cuda"), use_cache=False).last_hidden_state[:, -1].float()
        scores = (h @ params.T).cpu()
        torch.cuda.synchronize()
        elapsed = time.monotonic()-s
        require(scores.shape == (2, 10) and torch.isfinite(scores).all(), "logits")
        return dict(stamps=stamp(items), scores=scores.tolist(), seconds=elapsed,
                    tokens=lengths, free=guard(torch, RESERVE))

    n = batches = 0
    with torch.inference_mode(), (out/"scores.jsonl").open("x") as f:
        for i, (ordinal, v) in enumerate(inputs(data, pin)):
            values = {arm: forward(v[arm]) for arm in rotate(i, len(v) > 1)}
            batches += len(values)
            if not i:
                check = forward(v["B"])
                dump(out/"repeat.json", check)
                np.testing.assert_array_equal(check["scores"], values["B"]["scores"])
            require(len({tuple(x["tokens"]) for x in values.values()}) == 1, "token budget")
            print(json.dumps(dict(i=ordinal, values=values), allow_nan=False), file=f, flush=True)
            n += 1
            if n % 20 == 0:
                print(key, n, round(time.monotonic()-ready, 2), flush=True)
    require(n == 140 and batches == 749, "incomplete")
    stats = dict(images=n, inputs=batches*2, repeat=2, init_s=round(ready-start, 3),
                 elapsed_s=round(time.monotonic()-ready, 3), peak_mib=round(torch.cuda.max_memory_allocated()/MIB, 1))
    dump(out/"seal.json", dict(stats=stats, key=key, views=pin, code=digest(Path(__file__)),
                               plan=digest(design.PLAN), files={p.name: digest(p) for p in out.iterdir()}))
    print(key, stats, digest(out/"seal.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in "key bank models data pin out".split():
        cli.add_argument(name, type=str if name in ("key", "pin") else Path)
    run(*vars(cli.parse_args()).values())
