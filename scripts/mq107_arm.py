"""Additional arm detector for the MQ107 support experiment.

python -B scripts/mq107_arm.py MQ106_VISOR RGB PRIOR MODELS NEW
Uses the same locked photos and detector as mq107_detect, with a single arm query.
"""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

from mq8_data import digest, dump
from mq33_inputs import DETECTOR, REVISION, WEIGHTS
from mq33_backends import processor, prepare, decode
from mq33_routing import suppressed
from mq77_policy import require
from mq106_capture import photo
from mq106_inputs import SEED
from mq107_detect import requests, INPUT, PLAN

PROTOCOL = PLAN.with_name("support.md")


def run(folder, root, prior, models, out):
    import torch
    from transformers import AutoModelForZeroShotObjectDetection
    images = requests(folder)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one assigned device")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.16, 0)
    weights = {k: v for k, v in WEIGHTS.items() if k.startswith(DETECTOR+"/")}
    require(len(weights) == 8 and all(digest(models/k) == v for k, v in weights.items()), "weights")
    out.mkdir()
    print("arm", len(images), os.getpid(), torch.cuda.get_device_name(), flush=True)
    t = time.monotonic()
    proc = processor(models)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        str(models/DETECTOR), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32).eval().to("cuda:0")
    torch.cuda.synchronize()
    start = time.monotonic()
    with torch.inference_mode(), (out/"raw.jsonl").open("x") as sink:
        for i, row in enumerate(images):
            im = photo(row, root, prior)
            require(im.size == (1920, 1080), "VISOR image")
            batch = prepare(proc, im, "arm").to("cuda:0")
            raw = decode(proc, model(**batch), batch["input_ids"], im.size)
            if not i:
                require(raw == decode(proc, model(**batch), batch["input_ids"], im.size), "repeat")
                print("repeat matched", flush=True)
            boxes, rejected = suppressed(raw, "arm", im.size)
            print(json.dumps(dict(sha=row["sha"], raw=raw, boxes=boxes, rejected=rejected),
                             allow_nan=False), file=sink, flush=True)
            if (i+1) % 100 == 0:
                print(i+1, round(time.monotonic()-start, 3), flush=True)
    stats = dict(images=len(images), repeat=1, elapsed_s=round(time.monotonic()-start, 3),
                 init_s=round(start-t, 3), peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 2),
                 model=DETECTOR, revision=REVISION, device=torch.cuda.get_device_name(0), seed=SEED,
                 versions={k: version(k) for k in ("torch", "transformers", "torchvision", "numpy", "pillow")})
    dump(out/"seal.json", dict(stats=stats, weights=weights, code=digest(Path(__file__)),
                              plan=digest(PROTOCOL), inputs=INPUT, files={"raw.jsonl": digest(out/"raw.jsonl")}))
    print(stats, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=5, type=Path)
    run(*cli.parse_args().paths)
