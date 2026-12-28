"""Capture the three fixed N views on one idle GPU, without training answers.

python -B scripts/mq111_capture.py q4|q8 MQ8 MODELS MQ84_DATA PAIRED PIN NEW
"""
import argparse
import hashlib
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
from mq84_capture import DATA
from mq111_geometry import pairs, PLAN

TRIAL = PLAN.with_name("trial.md")
ARMS = "BTC"


def rotate(i):
    j = i % 3
    return ARMS[j:]+ARMS[:j]


def views(original, masks):
    require(len(original) == 2 and masks.shape == (2, *original[0][0].size[::-1]), "axes")
    a, b = [np.asarray(im) for im, _ in original]
    require(not (np.any(a != b, axis=-1) & masks.any(0)).any(), "overwritten ring")
    result = {"B": original}
    for k, mask in zip("TC", masks, strict=True):
        result[k] = []
        for im, text in original:
            rgb = np.array(im)
            rgb[mask] = 128
            result[k].append((Image.fromarray(rgb), text))
    return result


def inputs(data, paired, pin):
    seal(data, DATA)
    index = {r["i"]: r for r in load(data/"views.json") if r["panel"] == "transfer"}
    require(len(index) == 128, "historical set")
    for r, masks in pairs(paired, pin):
        if not 112 <= r["i"] < 354:
            continue
        old = index.pop(r["i"]-112)
        require(r["h"] == old["h"] and all(r[k] == old["im"][k] for k in
                ("points", "person", "sha", "size", "name")), "person and wrists")
        base, stamps = requests(old)
        require(stamps == old["stamps"], "old RGB/text")
        yield r["i"], views(base["N"], masks)


def stamp(items):
    return [[hashlib.sha256(im.tobytes()).hexdigest(), hashlib.sha256(t.encode()).hexdigest()]
            for im, t in items]


def run(key, bank, models, data, paired, pin, out):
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

    n = 0
    with torch.inference_mode(), (out/"scores.jsonl").open("x") as f:
        for i, (ordinal, v) in enumerate(inputs(data, paired, pin)):
            values = {arm: forward(v[arm]) for arm in rotate(i)}
            if not i:
                check = forward(v["B"])
                dump(out/"repeat.json", check)
                np.testing.assert_array_equal(check["scores"], values["B"]["scores"])
            require(len({tuple(x["tokens"]) for x in values.values()}) == 1, "token budget")
            print(json.dumps(dict(i=ordinal, values=values), allow_nan=False), file=f, flush=True)
            n += 1
            if n % 20 == 0:
                print(key, n, round(time.monotonic()-ready, 2), flush=True)
    require(n == 76, "incomplete")
    stats = dict(images=n, inputs=6*n, repeat=2, init_s=round(ready-start, 3),
                 elapsed_s=round(time.monotonic()-ready, 3), peak_mib=round(torch.cuda.max_memory_allocated()/MIB, 1))
    dump(out/"seal.json", dict(stats=stats, key=key, data=DATA, paired=pin, code=digest(Path(__file__)),
                               trial=digest(TRIAL), files={p.name: digest(p) for p in out.iterdir()}))
    print(key, stats, digest(out/"seal.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in "key bank models data paired pin out".split():
        cli.add_argument(name, type=str if name in ("key", "pin") else Path)
    run(*vars(cli.parse_args()).values())
