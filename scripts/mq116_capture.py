"""Render matched MQ105 prompts and capture only selected InternVL logits.

python -B scripts/mq116_capture.py VIEWS PIN LOCAL_MODEL NEW
Reads private rendering rows only. No gold or predictions enter model inputs.
"""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import time

from mq8_data import digest, dump
from mq34_views import specifications
from mq77_inputs import load, seal
from mq77_policy import require
from mq91_backend import tokenizer, local_model, forward, SEED, REVISION
from mq91_views import texts
from mq105_capture import views

PROMPTS = "ELN"


def matched(r):
    frames, explicit, arms = views(r)
    require(arms == ("restore",) and len(frames) == 2, "wrong rendering")
    prompt = dict(question=r["question"], options=r["options"])
    specs, _ = specifications(prompt, r["part"], {"pair": r["alt_xy"]})
    jobs = {a: [] for a in PROMPTS}
    for name, text, points, swap in specs[2:]:
        variants = texts(text, r["part"], r["alt_h"], r["photo"]["sha"], swap)
        for a in jobs:
            jobs[a].append((a, swap, (name, variants[a], points, swap)))
    require(jobs["E"] == explicit, "explicit replay")
    return frames, jobs


def main(folder, pin, root, out):
    import torch
    seal(folder, pin)
    rows = load(folder/"views.json")
    require(len(rows) == len({r["i"] for r in rows}) == 36, "restored rows")
    out.mkdir()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(.30)
    start = time.monotonic()
    print("pid", os.getpid(), "seed", SEED, "rev", REVISION, flush=True)
    tok = tokenizer(root)
    model = local_model(root)
    torch.cuda.synchronize()
    loaded = time.monotonic()
    data, checked = [], set()
    with torch.inference_mode():
        for r in rows:
            frames, jobs = matched(r)
            check = r["part"] not in checked
            scores = {}
            for a in PROMPTS:
                if os.environ.get("MQ116_SHARED") == "1":
                    if torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved() < 29000*2**20:
                        raise RuntimeError("insufficient shared GPU headroom")
                    time.sleep(.55)
                scores[a] = forward(model, tok, frames, jobs[a], check=check)
            checked.add(r["part"])
            data.append(dict(i=r["i"], scores=scores))
            if check or len(data) % 12 == 0:
                print("captured", len(data), sorted(checked), flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic()
    stats = dict(shared=os.environ.get("MQ116_SHARED") == "1", rows=len(data), inputs=len(data)*6, load_s=round(loaded-start, 2),
                 capture_s=round(elapsed-loaded, 2), peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1),
                 device=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                 versions={k: version(k) for k in ("numpy", "pillow", "torch", "transformers")})
    dump(out/"logits.json", data)
    dump(out/"seal.json", dict(files={"logits.json": digest(out/"logits.json")},
                               code=digest(Path(__file__)), inputs=pin, model=REVISION,
                               seed=SEED, stats=stats))
    print(stats, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("pin")
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
