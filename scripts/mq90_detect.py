"""Run one frozen Grounding DINO tiny request per HICO train photo, on one GPU.

python -B scripts/mq90_detect.py REQUESTS HICO MODELS NEW
Each request has only a filename for lookup, checksum, size and one noun.
"""
import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import time

from PIL import Image

from mq8_data import digest, dump
from mq23_join import training
from mq33_inputs import ensure, DETECTOR, REVISION, WEIGHTS
from mq33_backends import processor, prepare, decode
from mq33_routing import suppressed

PIN = "86155e0da0a445e231fd24f6f2e70645db7fd130ccf26c01ea173be110ccb2da"
EXT = "092d2b7ef5be3de7df93b8d99a2ded2d037985d0c0d9fa036bb793941309ec03"
SPEC = Path(__file__).resolve().parents[1]/"reports/mq90_grounding/detection.md"


def requests(path):
    ensure(digest(path) == PIN and digest(SPEC) == EXT, "inputs")
    rows = json.loads(path.read_bytes())
    ensure(len(rows) == len({v["sha"] for v in rows}) == 422 and
           all(set(v) == {"file", "size", "sha", "name"} for v in rows), "fields")
    for v in rows:
        training(v["file"])
    return rows


def run(path, images, models, out):
    import torch
    from transformers import AutoModelForZeroShotObjectDetection
    rows = requests(path)
    ensure(torch.cuda.is_available() and torch.cuda.device_count() == 1, "expose one GPU")
    torch.set_num_threads(2)
    torch.manual_seed(20261227)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = {k: v for k, v in WEIGHTS.items() if k.startswith(DETECTOR+"/")}
    ensure(len(weights) == 8 and all(digest(models/k) == v for k, v in weights.items()), "weights")
    out.mkdir()
    t = time.monotonic()
    proc = processor(models)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(
        str(models/DETECTOR), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32).eval().to("cuda:0")
    torch.cuda.synchronize()
    start = time.monotonic()
    counts = Counter()
    with torch.inference_mode(), (out/"raw.jsonl").open("x") as f:
        for i, v in enumerate(rows):
            p = images/v["file"]
            ensure(digest(p) == v["sha"], "photo")
            with Image.open(p) as im:
                ensure(im.format == "JPEG" and list(im.size) == v["size"], "size")
                batch = prepare(proc, im.convert("RGB"), v["name"]).to("cuda:0")
                raw = decode(proc, detector(**batch), batch["input_ids"], im.size)
            torch.cuda.synchronize()
            boxes, rejected = suppressed(raw, v["name"], v["size"])
            counts.update(rejected)
            print(json.dumps(dict(sha=v["sha"], raw=raw, boxes=boxes, rejected=rejected),
                             allow_nan=False), file=f, flush=True)
            if i % 50 == 0:
                print(i+1, round(time.monotonic()-start, 3), flush=True)
    metrics = dict(calls=len(rows), elapsed_s=round(time.monotonic()-start, 3),
                   init_s=round(start-t, 3), peak_MiB=round(torch.cuda.max_memory_allocated()/2**20, 2),
                   model=DETECTOR, revision=REVISION, device=torch.cuda.get_device_name(0),
                   inputs=PIN, spec=EXT, seed=20261227, rejected=dict(counts),
                   versions={k: version(k) for k in ("torch", "transformers", "torchvision", "numpy", "pillow")})
    dump(out/"seal.json", dict(metrics=metrics, weights=weights, code=digest(Path(__file__)),
                              files={"raw.jsonl": digest(out/"raw.jsonl")}))
    print(metrics)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in "requests hico models out".split():
        ap.add_argument(field, type=Path)
    run(*vars(ap.parse_args()).values())
