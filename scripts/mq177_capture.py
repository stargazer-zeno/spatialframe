"""Run three matched MQ177 controls on one GPU. No reference file is used.

python -B scripts/mq177_capture.py q4|q8 BANK MODELS PANEL PIN NEW [--shared]
One full capture per model. Keep scores and device metadata private.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from mq8_data import digest, dump
from mq53_vision import MIB, CAP, RESERVE, guard
from mq77_inputs import load, seal
from mq77_policy import require
from mq176_capture import WORDS, IDS, PILOT, configure, measure, code as parent
from mq176_views import scores
from mq177_views import N, render, schedule


def code():
    return dict(parent(), **{k:digest(Path(__file__).with_name(k))
                            for k in ("mq177_views.py", "mq177_capture.py")})


def processes():
    """NVML lists host PIDs, which can differ from PIDs in a container."""
    try:
        out = subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                                       "--query-compute-apps=pid,used_gpu_memory",
                                       "--format=csv,noheader,nounits"], text=True, timeout=10)
        return [tuple(map(int, row.split(","))) for row in out.splitlines() if row.strip()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def alone(initial, current, reserved, used):
    """Only claim a sole worker following an idle check and a memory match."""
    if initial != [] or not current or len(current) != 1 or len(current[0]) != 2:
        return None
    pid, mib = current[0]
    if pid > 0 and reserved > 0 and -16 <= mib-reserved <= 2048 and abs(mib-used) < 256:
        return pid
    return None


def controls(torch, model, pro, weights, row, expected, i, shared):
    images, prompts, stamp = render(row)
    require(stamp == expected, "paired inputs")
    values, elapsed = {}, 0.
    for name, arms in schedule(i).items():
        tick = time.monotonic()
        block = {a:measure(torch, model, pro, weights, images[name[1]], prompts[name[0]][a])
                 for a in arms}
        scores(block)
        elapsed += sum(z["seconds"] for z in block.values())
        values[name] = block
        if shared:
            time.sleep(max(0.5, 4*(time.monotonic()-tick)))
    grid = values["WO"]["L"]["grid"]
    for b in values.values():
        require(all(z["grid"] == grid for z in b.values()), "visual token mismatch")
    for a in values["WO"]:
        require(values["WO"][a]["tokens"] == values["WM"][a]["tokens"], "wrong prompt")
    return dict(i=i, values=values, shared=shared, stamp=stamp), elapsed


def main(key, bank, models, panel, pin, out, shared=False):
    initial = processes()
    import torch
    import transformers
    import PIL
    start = time.monotonic()
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
            torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "GPU")
    seal(panel, pin)
    requests = load(panel/"requests.json")
    stamps = load(panel/"stamps.json")
    require(len(requests) == len(stamps) == N, "input coverage")
    cfg, pro = configure(key, bank, models)
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    free = guard(torch, CAP[key]+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP[key]*MIB/torch.cuda.mem_get_info()[1], 0)
    out.mkdir()
    shared = bool(shared or initial != [])
    dump(out/"config.json", dict(key=key, initial=initial, words=WORDS, yesno=IDS[key], free=free, cap=CAP[key],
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
    free_now, capacity = torch.cuda.mem_get_info()
    owner = alone(initial, processes(), torch.cuda.memory_reserved()/MIB, (capacity-free_now)/MIB)
    shared = shared or owner is None
    ready = time.monotonic()
    print(key, "ready", round(ready-start, 2), "shared", shared, flush=True)
    forward = 0.
    with torch.inference_mode(), (out/"scores.jsonl").open("x") as f:
        for i, row in enumerate(requests):
            if not shared:
                current = processes()
                if not current or len(current) != 1 or current[0][0] != owner:
                    print(key, "switching to low duty at", i, flush=True)
                    shared = True
            result, cost = controls(torch, model, pro, weights, row, stamps[i], i, shared)
            forward += cost
            print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=f, flush=True)
            count = i+1
            if count == PILOT:
                elapsed = time.monotonic()-ready
                estimate = (N-PILOT)*elapsed/PILOT
                peak = torch.cuda.max_memory_allocated()/MIB
                check = dict(n=PILOT, inputs=PILOT*18, shared=shared, elapsed_s=elapsed,
                             remaining_estimate_s=estimate, peak_mib=peak,
                             free_mib=guard(torch, RESERVE))
                dump(out/"pilot.json", check)
                print("pilot", key, check, flush=True)
                require(np.isfinite(forward) and forward > 0 and peak <= CAP[key]
                        and estimate < 2400-(time.monotonic()-start), "resource estimate")
            if count % 20 == 0 or count == N:
                print(key, count, "elapsed", round(time.monotonic()-ready, 2),
                      "shared", shared, flush=True)
    stats = dict(n=N, inputs=18*N, initialization_s=ready-start, elapsed_s=time.monotonic()-ready,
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
