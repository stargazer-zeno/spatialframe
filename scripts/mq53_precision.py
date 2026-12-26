"""Localize MQ53 single-image vs batched discrepancies before any labels.

python -B scripts/mq53_precision.py smoke q4 ARCHIVE MODELS INPUT NEW --share
Runs only the first pilot image. Never creates a feature-training seal.
"""
import argparse
from pathlib import Path
import os
import time

import torch
import transformers

from mq8_data import dump, digest
from mq16_fit import require
from mq34_vlm import processor, settings
from mq52_inputs import batch
from mq52_pilot import extract, read_slots, compare
from mq53_vision import CAP, MIB, RESERVE, records, guard


def dist(x, y):
    return float((x.float()-y.float()).norm()/y.float().norm().clamp_min(1e-12))


def probe(model, key, data, r, share):
    captures = []
    def observe(name):
        def hook(m, args, v):
            captures[-1][name] = v.detach().clone()
        return hook
    def before(m, args, kw):
        captures[-1]["rope"] = kw["position_ids"].clone()
        captures[-1]["embed"] = kw["inputs_embeds"].clone()
        if key == "q8":
            captures[-1]["deep"] = torch.cat(kw["deepstack_visual_embeds"]).clone()

    tower = model.visual
    hooks = [tower.patch_embed.register_forward_hook(observe("patch")),
             tower.blocks[0].register_forward_hook(observe("layer1")),
             tower.blocks[-1].register_forward_hook(observe("last")),
             tower.merger.register_forward_hook(observe("merge")),
             model.language_model.register_forward_pre_hook(before, with_kwargs=True)]
    def run(fn):
        captures.append({})
        start = time.monotonic()
        value = fn()
        torch.cuda.synchronize()
        if share:
            time.sleep(max(.25, 5*(time.monotonic()-start)))
        guard(torch, RESERVE)
        return value
    mask = data["mm_token_type_ids"].bool()
    full = dict(data, image_grid_thw=data["image_grid_thw"].repeat(4, 1),
                pixel_values=data["pixel_values"].repeat(4, 1))
    def native():
        return read_slots(model(**full, use_cache=False, return_dict=True).last_hidden_state, mask, r)
    try:
        cached = run(lambda: extract(model, key, data, r, False)[0])
        target = run(native)
        repeat = run(native)
    finally:
        for h in hooks:
            h.remove()
    a, b, c = captures
    results = dict(slots=compare(cached, target), repeat_slots=compare(target, repeat))
    for name in a:
        x, y = a[name], b[name]
        if name in ("patch", "layer1", "last", "merge"):
            x = x.repeat(4, 1)
        results[name] = dist(x, y)
        results["repeat_"+name] = dist(y, c[name])
    return results


def run(mode, key, archive, models, inputs, out, share):
    require(mode == "smoke" and os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
            and torch.cuda.device_count() == 1, "single device")
    torch.set_num_threads(1)
    cfg = settings(archive, key)
    torch.manual_seed(cfg["seed"])
    pro = processor(models, cfg)
    r = records(inputs, key, mode)[1][0]
    out.mkdir()
    guard(torch, CAP[key]+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP[key]*MIB/torch.cuda.mem_get_info()[1], 0)
    cls = transformers.Qwen3_5ForConditionalGeneration if key == "q4" else transformers.AutoModelForImageTextToText
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map={"": "cuda:0"}).eval().model
    data = {k: v.to("cuda") for k, v in batch(pro, r).items()}
    results = {}
    with torch.inference_mode():
        for setting in ("native", "strict", "fp32vision"):
            if setting == "strict":
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            if setting == "fp32vision":
                model.visual.float()
            outcome = probe(model, key, data, r, share)
            print(setting, outcome, flush=True)
            results[setting] = outcome
            dump(out/(setting+".json"), outcome)
            if setting == "strict" and outcome["slots"] <= .05:
                break
    dump(out/"diagnosis.json", dict(code=digest(Path(__file__)), model=key, results=results,
                                     peak=torch.cuda.max_memory_reserved(), pid=os.getpid()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke"])
    parser.add_argument("key", choices=list(CAP))
    for arg in ("archive", "models", "inputs", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--share", action="store_true")
    run(**vars(parser.parse_args()))
