"""Measure MQ178 full-scene HICO prompts on one GPU. No reference file is used.

python -B scripts/mq178_capture.py q4|q8 BANK MODELS PANEL PIN NEW [--shared]
One full capture per model. Keep scores and device metadata private.
"""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from mq8_data import digest, dump
from mq53_vision import MIB, CAP, RESERVE, guard
from mq77_inputs import load, seal
from mq77_policy import require
from mq176_capture import WORDS, IDS, PILOT, configure, measure, rotate
from mq176_views import scores
from mq177_capture import alone, processes, code as parent
from mq178_views import N, render
from mq77_policy import sign


def code():
    return dict(parent(), **{k:digest(Path(__file__).with_name(k)) for k in
                            ("mq178_views.py","mq178_capture.py","mq58_capture.py","mq57_prepare.py")})


def controls(torch, model, pro, weights, row, expected, i, shared):
    images, prompts, stamp = render(row)
    require(stamp == expected, "original RGB and prompts")
    tick = time.monotonic()
    values = {a:measure(torch,model,pro,weights,images,prompts[a]) for a in rotate(i)}
    require(all(z["grid"] == values["L"]["grid"] for z in values.values()),"fixed visual grid")
    scores(values)
    if shared:
        time.sleep(max(0.5,4*(time.monotonic()-tick)))
    return dict(i=i,values=values,shared=shared,stamp=stamp),sum(z["seconds"] for z in values.values())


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
    reference = np.array(load(panel/"pilot.json")[key])
    require(reference.shape == (PILOT,2),"legacy pair margins")
    margins = []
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
            if count <= PILOT:
                margins.append(scores(result["values"])[0])
            if count == PILOT:
                changes = int(sum(sign(np.mean(margins,1)) != sign(reference.mean(1))))
                drift = float(abs(np.array(margins)-reference).max())
                elapsed = time.monotonic()-ready
                estimate = (N-PILOT)*elapsed/PILOT
                peak = torch.cuda.max_memory_allocated()/MIB
                check = dict(n=PILOT, inputs=PILOT*6, changes=changes, max_delta=drift,
                              shared=shared, elapsed_s=elapsed,
                             remaining_estimate_s=estimate, peak_mib=peak,
                             free_mib=guard(torch, RESERVE))
                dump(out/"pilot.json", check)
                print("pilot", key, check, flush=True)
                require(np.isfinite(forward) and forward > 0 and peak <= CAP[key]
                        and estimate < 2400-(time.monotonic()-start), "resource estimate")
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
