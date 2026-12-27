"""Run MQ91 without labels on a single assigned GPU. No gradients or decoding.

python -B scripts/mq91_capture.py smoke|train INPUTS MODEL_DIR OUT [--pilot SMOKE]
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
from mq91_backend import REVISION, SEED, local_model, tokenizer, forward
from mq91_views import specifications_for, pictures, sample

INPUTS = "2a90eb33cf5e66751db06e147f626236b4ff20661772c6d8b17fce881e490b64"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq91_internvl/protocol.md"
PLAN = "194ad9a0d0c15ce903ae85ef021817ed473b9252ea6eb6aa730faae7b8dcaed2"


def code():
    return {k: digest(Path(__file__).with_name(k+".py")) for k in (
        "mq91_inputs", "mq91_capture", "mq91_views", "mq91_backend",
        "mq8_vlm", "mq33_inputs", "mq34_views", "mq16_features", "mq55_geometry", "mq31_chains")}


def design(inputs):
    meta = seal(inputs, INPUTS)
    require(meta["code"] == code()["mq91_inputs"] and digest(PROTOCOL) == PLAN, "input revision")
    rows = load(inputs/"rows.json")
    require(len(rows) == 609 and sum(len(specifications_for(r)) for r in rows) == 8616, "coverage")
    return rows


def run(mode, inputs, model_dir, out, pilot):
    import torch
    rows = design(inputs)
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
        for n, j in enumerate(pick if small else range(len(rows)), 1):
            r = rows[j]
            specs = specifications_for(r)
            images = pictures(image(r["photo"]), specs)
            require(len(set(im.tobytes() for im in images)) == len(images), "identical images")
            z = forward(model, tok, images, specs, check=small)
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
    require(pins == code() and (small or (total == 8616 and len(drifts) == len(pick))), "unsealed")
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
