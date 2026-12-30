"""Single-card MQ154 training-side object detector check.

python -B scripts/mq154_detect.py INPUTS PIN HICO MODELS NEW
Only image pixels and two separate class text prompts enter the local detector.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import re
import time

from mq8_data import digest, dump
from PIL import Image

from mq23_join import training
from mq33_inputs import DETECTOR, REVISION, WEIGHTS
from mq33_backends import processor, prepare, decode
from mq33_routing import suppressed
from mq77_inputs import load
from mq77_policy import require

SEED = 20261230
PLAN = Path(__file__).resolve().parents[1]/"reports/mq154_identity/protocol.md"


def requests(folder, pin):
    meta = load(folder/"seal.json", pin)
    require(meta["plan"] == digest(PLAN) and meta["code"] == digest(
        Path(__file__).with_name("mq154_images.py")), "request version")
    rows = load(folder/"inputs.json", meta["files"]["inputs.json"])
    require(2 <= len(rows) <= 48 and len({r["sha"] for r in rows}) == len(rows), "unique requests")
    for r in rows:
        training(r["file"])
        require(set(r) == {"file", "sha", "size", "noun"} and r["noun"] != "person"
                and re.fullmatch(r"[a-z]+(?:_[a-z]+){0,3}", r["noun"])
                and not {"right", "left"}.intersection(r["noun"].split("_")), "request fields")
    return rows


def run(folder, pin, images, models, out):
    import torch
    from transformers import AutoModelForZeroShotObjectDetection
    rows = requests(folder, pin)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "single CUDA device")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.16, 0)
    weights = {k: v for k, v in WEIGHTS.items() if k.startswith(DETECTOR+"/")}
    require(len(weights) == 8 and all(digest(models/k) == v for k, v in weights.items()), "model")
    out.mkdir()
    start = time.monotonic()
    proc = processor(models)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        str(models/DETECTOR), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32).eval().to("cuda:0")
    torch.cuda.synchronize()
    ready = time.monotonic()
    print("Initialized", torch.cuda.get_device_name(), round(ready-start, 3), flush=True)
    with torch.inference_mode(), (out/"raw.jsonl").open("x") as f:
        for i, r in enumerate(rows):
            t = time.monotonic()
            path = images/r["file"]
            require(digest(path) == r["sha"], "photo")
            row = dict(sha=r["sha"])
            with Image.open(path) as im:
                require(im.format == "JPEG" and list(im.size) == r["size"], "size")
                for role, name in (("actors", "person"), ("objects", r["noun"])):
                    batch = prepare(proc, im.convert("RGB"), name).to("cuda:0")
                    raw = decode(proc, model(**batch), batch["input_ids"], im.size)
                    boxes, rejected = suppressed(raw, name, r["size"])
                    row[role] = dict(raw=raw, boxes=boxes, rejected=rejected)
            torch.cuda.synchronize()
            row["seconds"] = round(time.monotonic()-t, 5)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(i+1, len(row["actors"]["boxes"]), len(boxes), row["seconds"], flush=True)
    stats = dict(init_s=round(ready-start, 5), elapsed_s=round(time.monotonic()-ready, 5),
                 peak_MiB=round(torch.cuda.max_memory_allocated()/2**20, 2), calls=2*len(rows),
                 device=torch.cuda.get_device_name(), model=DETECTOR, revision=REVISION, seed=SEED,
                 versions={k: version(k) for k in ("torch", "numpy", "torchvision", "transformers", "pillow")})
    dump(out/"seal.json", dict(inputs=pin, weights=weights, plan=digest(PLAN), metrics=stats,
                               code=digest(Path(__file__)), files={"raw.jsonl": digest(out/"raw.jsonl")}))
    print(stats, digest(out/"seal.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("folder", "pin", "images", "models", "out"):
        p.add_argument(field, type=str if field == "pin" else Path)
    run(**vars(p.parse_args()))
