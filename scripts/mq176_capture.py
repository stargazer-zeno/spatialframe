"""Capture MQ176 on one assigned GPU from frozen requests, without labels.

python -B scripts/mq176_capture.py q4|q8 BANK MODELS PANEL PIN NEW [--shared]
BANK holds the original model configs. Never reuse a partial output directory.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from mq8_data import digest, dump
from mq34_vlm import settings, processor
from mq53_vision import MIB, CAP, RESERVE, guard
from mq57_capture import batch
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq176_views import ARMS, WORDS, REV, IDS, inputs, scores

PILOT = 8
N = 223


def code():
    return {name: digest(Path(__file__).with_name(name)) for name in
            ("mq176_capture.py", "mq176_views.py", "mq34_vlm.py", "mq57_capture.py", "mq8_vlm.py")}


def assigned_busy():
    uid = os.environ["CUDA_VISIBLE_DEVICES"]
    listing = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                       "--format=csv,noheader"], text=True, timeout=12)
    return any(fields[0].strip() == uid and fields[1].strip() != str(os.getpid())
               for fields in (line.split(",") for line in listing.splitlines()) if len(fields) == 2)


def rotate(i):
    k = i % 3
    return ARMS[k:]+ARMS[:k]


def configure(key, bank, models):
    cfg = settings(bank, key)
    require((cfg["attention"], cfg["dtype"], cfg["seed"], cfg["revision"]) ==
            ("sdpa", "bfloat16", 20261225, REV[key]), "configuration")
    pro = processor(models, cfg)
    yesno = [pro.tokenizer.encode(word, add_special_tokens=False) for word in WORDS]
    require(yesno == [[i] for i in IDS[key]] and
            len(set(cfg["ids"]+IDS[key])) == 14, "word ids")
    return cfg, pro


def measure(torch, model, pro, weights, views, prompt):
    guard(torch, RESERVE)
    pack = batch(pro, [(v, prompt) for v in views])
    tokens = pack["attention_mask"].sum(1).tolist()
    require(tokens[0] == tokens[1] > 0 and pack["attention_mask"].all().item() and
            torch.equal(pack["input_ids"][0], pack["input_ids"][1]), "equal text in pair")
    grid = pack["image_grid_thw"].tolist()
    require(len(grid) == 2 and grid[0] == grid[1], "visual grid")
    start = time.monotonic()
    h = model.model(**pack.to("cuda"), use_cache=False).last_hidden_state[:, -1].float()
    logits = torch.cat([h @ w.T for w in weights], dim=1).cpu()
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    require(logits.shape == (2, 14) and torch.isfinite(logits).all().item(), "scores")
    return dict(scores=logits.tolist(), tokens=tokens, grid=grid, seconds=elapsed,
                free_mib=guard(torch, RESERVE))


def main(key, bank, models, panel, pin, out, shared=False):
    import torch
    import transformers
    import PIL
    start = time.monotonic()
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
            torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "GPU")
    seal(panel, pin)
    requests = load(panel/"requests.json")
    stamps = load(panel/"stamps.json")
    original = np.array(load(panel/"pilot.json")[key])
    require(len(requests) == len(stamps) == N and original.shape == (PILOT, 2), "input coverage")
    cfg, pro = configure(key, bank, models)
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    free = guard(torch, CAP[key]+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP[key]*MIB/torch.cuda.mem_get_info()[1], 0)
    out.mkdir()
    shared = bool(shared or assigned_busy())
    dump(out/"config.json", dict(key=key, words=WORDS, yesno=IDS[key], free=free, cap=CAP[key],
         device=torch.cuda.get_device_name(), uuid=os.environ["CUDA_VISIBLE_DEVICES"],
         pid=os.getpid(), host=os.uname().nodename, batch=2, shared=shared, pillow=PIL.__version__,
         numpy=np.__version__, **{k:cfg[k] for k in ("model", "revision", "seed", "ids", "pixels",
         "torch", "transformers", "python", "cuda", "attention", "dtype", "metadata")}))
    print(key, "loading", os.getpid(), free, "shared", shared, flush=True)
    cls = transformers.Qwen3_5ForConditionalGeneration if key == "q4" else transformers.AutoModelForImageTextToText
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    weights = [model.get_output_embeddings().weight[ids].float().detach() for ids in
               (cfg["ids"], IDS[key])]
    torch.cuda.synchronize()
    ready = time.monotonic()
    print(key, "ready", round(ready-start, 2), flush=True)
    pilot = []
    forward = 0.
    with torch.inference_mode(), (out/"scores.jsonl").open("x") as f:
        for i, row in enumerate(requests):
            if i % 8 == 0:
                shared = bool(shared or assigned_busy())
            images, texts, stamp = inputs(row)
            require(stamp == stamps[i], "pixels and prompts")
            tick = time.monotonic()
            values = {k:measure(torch, model, pro, weights, images, texts[k]) for k in rotate(i)}
            require(all(v["grid"] == values["L"]["grid"] for v in values.values()), "grid drift")
            c, _, _ = scores(values)
            forward += sum(v["seconds"] for v in values.values())
            print(json.dumps(dict(i=i, stamp=stamp, values=values, shared=shared),
                             allow_nan=False, separators=(",", ":")), file=f, flush=True)
            if shared:
                time.sleep(max(0.5, 4*(time.monotonic()-tick)))
            count = i+1
            if count <= PILOT:
                pilot.append(c)
            if count == PILOT:
                elapsed = time.monotonic()-ready
                drift = abs(np.array(pilot)-original)
                remained = (N-PILOT)*elapsed/PILOT
                mean = np.array(pilot).mean(1)
                changed = int(sum(sign(mean) != sign(original.mean(1))))
                peak = torch.cuda.max_memory_allocated()/MIB
                check = dict(n=PILOT, changes=changed, max_delta=float(drift.max()),
                             elapsed_s=elapsed, remaining_estimate_s=remained, peak_mib=peak,
                             free_mib=guard(torch, RESERVE), inputs=6*PILOT)
                dump(out/"pilot.json", check)
                print("pilot", key, check, flush=True)
                require(np.isfinite(drift).all() and peak <= CAP[key] and
                        remained < 2400-(time.monotonic()-start), "resource estimate")
            if count % 20 == 0 or count == N:
                print(key, count, "elapsed", round(time.monotonic()-ready, 2),
                      "shared", shared, flush=True)
    stats = dict(n=N, inputs=6*N, initialization_s=ready-start, elapsed_s=time.monotonic()-ready,
                 forward_s=forward, peak_mib=torch.cuda.max_memory_allocated()/MIB,
                 reserved_mib=torch.cuda.max_memory_reserved()/MIB)
    dump(out/"seal.json", dict(key=key, stats=stats, parent=pin, code=code(),
         files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(stats, flush=True)
    print("capture seal", key, digest(out/"seal.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key", choices=("q4", "q8"))
    for arg in ("bank", "models", "panel", "pin", "out"):
        cli.add_argument(arg, type=str if arg == "pin" else Path)
    cli.add_argument("--shared", action="store_true")
    main(**vars(cli.parse_args()))
