"""Run MQ92 without labels on a single assigned GPU. No gradients or decoding.

python -B scripts/mq92_capture.py smoke|train INPUTS MODEL_DIR OUT [--pilot SMOKE]
Output contains private next-token records, elapsed time and asset identities.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np

from mq8_data import digest, dump, read
from mq33_inputs import image
from mq77_inputs import load, seal
from mq77_policy import require
from mq91_backend import REVISION, SEED, local_model, tokenizer
from mq91_capture import design, code as code91, INPUTS
from mq92_slots import specs as specifications_for, pictures, sample, candidates
from mq92_backend import forward

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq92_clean/protocol.md"
PLAN = "e4e9364edf06323682b08d5f17a1120973ef50f4c26109a706cc7f964e8bddb0"


def code():
    return {**code91(), **{k: digest(Path(__file__).with_name(k+".py"))
                           for k in ("mq92_slots", "mq92_capture", "mq92_backend")}}


def run(mode, inputs, model_dir, out, pilot):
    import torch
    rows = design(inputs)
    require(digest(PROTOCOL) == PLAN and len(candidates(rows)) == 435, "phase")
    small = mode == "smoke"
    pins = code()
    require(small == (pilot is None), "pilot requirement")
    pick = sample(rows)
    reference = {}
    if not small:
        ref = seal(pilot, digest(pilot/"seal.json"))
        require(ref["mode"] == "smoke" and ref["code"] == pins and ref["plan"] == PLAN, "pilot")
        reference = {v["j"]: v for v in read(pilot/"raw.jsonl")}
        require(list(reference) == pick, "pilot selection")
    out.mkdir()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.monotonic()
    tok = tokenizer(model_dir)
    model = local_model(model_dir)
    torch.cuda.synchronize()
    t1 = time.monotonic()
    print(mode, "loaded", round(t1-t0, 3), flush=True)
    total, tokens, calls, views, tiles, padded = (0,)*6
    drifts = []
    with torch.inference_mode(), (out/"raw.jsonl").open("x") as stream:
        for n, j in enumerate(pick if small else candidates(rows), 1):
            r = rows[j]
            specs = specifications_for(r)
            images = pictures(image(r["photo"]), r)
            require(len(set(im.tobytes() for im in images)) == len(images), "identical images")
            z = forward(model, tok, images, specs, r, check=small)
            if j in reference:
                old = reference[j]
                require(all(old[k] == z[k] for k in ("tokens", "tiles", "views", "calls", "padded")), "pilot axes")
                error = float(np.max(np.abs(np.subtract(z["logits"], old["logits"]))))
                require(error <= .25, "pilot replication")
                drifts.append(error)
            total += len(specs)
            tokens += sum(z["tokens"])
            calls += z["calls"]
            views += z["views"]
            tiles += z["views"]*z["tiles"]
            padded += z["padded"]
            elapsed = time.monotonic()-t1
            print(json.dumps(dict(j=j, i=r["i"], keys=[s[0] for s in specs], seconds=round(elapsed, 4),
                                  **z), allow_nan=False), file=stream, flush=True)
            if small or n % 10 == 0 or n == 1:
                print("questions", n, "inputs", total, "tokens", tokens, "seconds", round(elapsed, 2),
                      "peak_MiB", int(torch.cuda.max_memory_allocated()/2**20), "check", z["drift"], flush=True)
    require(pins == code() and (small or (total == 7542 and len(drifts) == len(pick))), "unsealed")
    metrics = dict(inputs=total, tokens=tokens, padded=padded, batches=calls, views=views,
                   tiles=tiles, elapsed=round(time.monotonic()-t1, 3), loading=round(t1-t0, 3),
                   peak_MiB=round(torch.cuda.max_memory_allocated()/2**20, 2), device=torch.cuda.get_device_name(0),
                   versions={k: version(k) for k in ("torch", "torchvision", "transformers", "pillow",
                                                      "numpy", "timm", "accelerate", "einops")},
                   seed=SEED, model=REVISION, pilot_max=max(drifts, default=None))
    dump(out/"seal.json", dict(plan=PLAN, code=pins, inputs=INPUTS, mode=mode, metrics=metrics,
                               pilot=None if small else digest(pilot/"seal.json"),
                               files={"raw.jsonl": digest(out/"raw.jsonl")}))
    print(out/"seal.json", metrics, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["smoke", "train"])
    for k in ("inputs", "model_dir", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--pilot", type=Path)
    run(**vars(ap.parse_args()))
