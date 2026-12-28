"""Capture fixed hand candidates for MQ107 with one idle GPU.

python -B scripts/mq107_detect.py MQ106_VISOR RGB PRIOR MODELS NEW
One detector call per image and one repeat. No target, paired or hand geometry in the model.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

from mq8_data import digest, dump
from mq33_inputs import DETECTOR, REVISION, WEIGHTS
from mq33_backends import processor, prepare, decode
from mq33_routing import suppressed
from mq77_inputs import load
from mq77_policy import require
from mq106_capture import photo
from mq106_inputs import SEED

INPUT = "835b3d506f3763db1ae9c08c0b838a5883c22ba803df60c2c4cdde6cf76590d3"
PLAN = Path(__file__).resolve().parents[1]/"reports/mq107_hands/protocol.md"


def requests(folder):
    meta = load(folder/"seal.json", INPUT)
    rows = load(folder/"prompts.json", meta["files"]["prompts.json"])
    table = [{k: r[k] for k in ("file", "sha")} for r in rows]
    require(len(table) == len({r["sha"] for r in table}) == 764 and
            table == sorted(table, key=lambda r: r["sha"]), "image inventory")
    return table


def run(folder, root, prior, models, out):
    import os
    import torch
    from transformers import AutoModelForZeroShotObjectDetection
    rows = requests(folder)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one assigned device")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.16, 0)
    weights = {k: v for k, v in WEIGHTS.items() if k.startswith(DETECTOR+"/")}
    require(len(weights) == 8 and all(digest(models/k) == v for k, v in weights.items()), "weights")
    out.mkdir()
    print("hand", len(rows), os.getpid(), torch.cuda.get_device_name(), flush=True)
    t = time.monotonic()
    proc = processor(models)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(
        str(models/DETECTOR), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32).eval().to("cuda:0")
    torch.cuda.synchronize()
    start = time.monotonic()

    def infer(im):
        batch = prepare(proc, im, "hand").to("cuda:0")
        return decode(proc, detector(**batch), batch["input_ids"], im.size)

    with torch.inference_mode(), (out/"raw.jsonl").open("x") as f:
        for i, row in enumerate(rows):
            im = photo(row, root, prior)
            require(im.size == (1920, 1080), "VISOR image")
            raw = infer(im)
            if not i:
                require(raw == infer(im), "repeat")
                print("repeat matched", flush=True)
            boxes, rejected = suppressed(raw, "hand", im.size)
            print(json.dumps(dict(sha=row["sha"], raw=raw, boxes=boxes, rejected=rejected),
                             allow_nan=False), file=f, flush=True)
            if (i+1) % 100 == 0:
                print(i+1, round(time.monotonic()-start, 3), flush=True)
    stats = dict(images=len(rows), repeat=1, elapsed_s=round(time.monotonic()-start, 3),
                 init_s=round(start-t, 3), peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 2),
                 model=DETECTOR, revision=REVISION, device=torch.cuda.get_device_name(0), seed=SEED,
                 versions={k: version(k) for k in ("torch", "transformers", "torchvision", "numpy", "pillow")})
    dump(out/"seal.json", dict(stats=stats, weights=weights, code=digest(Path(__file__)),
                              plan=digest(PLAN), inputs=INPUT, files={"raw.jsonl": digest(out/"raw.jsonl")}))
    print(stats, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=5, type=Path)
    run(*cli.parse_args().paths)
