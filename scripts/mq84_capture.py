"""MQ84 training-image intervention capture, no fitting or QA keys.

python -B scripts/mq84_capture.py q4|q8 MQ8 MODELS DATA NEW
Select one verified idle GPU by UUID. Run each model in a new process.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from mq8_data import digest, dump
from mq34_vlm import batch as old_batch, settings, processor
from mq53_vision import guard, MIB, RESERVE, CAP
from mq57_capture import batch
from mq61_score import array
from mq77_inputs import MODELS, seal, load
from mq77_policy import require
from mq84_views import PLAN, PROTOCOL, SIZES, requests, rotation
import mq84_views

DATA = "484c736d0d47881dea10f0817096b9b8c1b47e44c4e1a7ad70af52296fb461a8"


def binding(data):
    info = seal(data, DATA)
    require(info["plan"] == digest(PROTOCOL) == PLAN and
            info["views"] == digest(Path(mq84_views.__file__)), "input binding")
    return dict(data=DATA, code=digest(Path(__file__)), views=info["views"], plan=PLAN)


def run(key, bank, models, data, out):
    import torch
    import transformers
    started = time.monotonic()
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
            and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "GPU")
    initial = binding(data)
    rows = load(data/"views.json")
    history = array(data/"history.npz")[key]
    pilot = load(data/"pilot.json")
    require(len(rows) == len(history) == 4+sum(SIZES), "coverage")
    cfg = settings(bank, key)
    require(cfg["attention"] == "sdpa" and cfg["dtype"] == "bfloat16", "precision")
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    pro = processor(models, cfg)
    free = guard(torch, CAP[key]+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP[key]*MIB/torch.cuda.mem_get_info()[1], 0)
    out.mkdir()
    dump(out/"config.json", dict(key=key, initial=initial, free=free, cap=CAP[key],
        device=torch.cuda.get_device_name(), uuid=os.environ["CUDA_VISIBLE_DEVICES"],
        host=os.uname().nodename, pid=os.getpid(), batch_size=2,
        **{k: cfg[k] for k in ("model", "revision", "seed", "ids", "pixels", "torch",
                               "transformers", "python", "cuda", "attention", "dtype")}))
    cls = (transformers.Qwen3_5ForConditionalGeneration if key == "q4"
           else transformers.AutoModelForImageTextToText)
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    params = model.get_output_embeddings().weight[cfg["ids"]].float().detach()
    print("ready", key, os.getpid(), guard(torch, RESERVE), flush=True)

    def forward(pack):
        remaining = guard(torch, RESERVE)
        count = pack["attention_mask"].sum(1).tolist()
        require(pack["attention_mask"][:, -1].all(), "padding")
        begin = time.monotonic()
        h = model.model(**pack.to("cuda"), use_cache=False).last_hidden_state[:, -1].float()
        scores = (h @ params.T).cpu()
        torch.cuda.synchronize()
        duration = time.monotonic()-begin
        require(scores.shape == (len(count), 10) and torch.isfinite(scores).all(), "logits")
        return dict(scores=scores.tolist(), tokens=count, seconds=duration,
                    free=min(remaining, guard(torch, RESERVE)))

    def observe(i):
        row = rows[i]
        views, stamps = requests(row)
        require(stamps == row["stamps"], "changed inputs")
        results, lengths, visual = {}, {}, {}
        for arm in rotation(i):
            pack = batch(pro, views[arm])
            for name in ("pixel_values", "image_grid_thw"):
                require(torch.equal(visual.setdefault(name, pack[name]), pack[name]), "changed pixels")
            ids = pack["input_ids"]
            require(torch.equal(ids[0], ids[1]) == (arm == "L"), "swap text")
            v = forward(pack)
            require(v["tokens"][0] == v["tokens"][1], "two orders")
            lengths[arm] = v["tokens"][0]
            results[arm] = v
            del pack
        require(lengths["E"] == lengths["N"] == lengths["X"] > lengths["L"], "control length")
        return dict(index=i, panel=row["panel"], i=row["i"], arms=results)

    with torch.inference_mode():
        check = forward(old_batch(pro, pilot["batch"]))
        dump(out/"mirror.json", check)
        np.testing.assert_array_equal(check["scores"], pilot["scores"][key])
        with (out/"pilot.jsonl").open("x") as file:
            for i in range(4):
                record = observe(i)
                print(json.dumps(record, allow_nan=False), file=file, flush=True)
                np.testing.assert_array_equal(record["arms"]["L"]["scores"], history[i])
        print("pilot matched", time.monotonic()-started, flush=True)
        main = time.monotonic()
        with (out/"scores.jsonl").open("x") as file:
            for i in range(4, len(rows)):
                record = observe(i)
                print(json.dumps(record, allow_nan=False), file=file, flush=True)
                if (i-3) % 25 == 0 or i+1 == len(rows):
                    print(key, i-3, len(rows)-4, time.monotonic()-main, guard(torch, RESERVE), flush=True)
        elapsed = time.monotonic()-main
    require(binding(data) == initial, "source changed")
    dump(out/"seal.json", dict(inputs=8*(len(rows)-4), preflight=36,
         seconds=elapsed, total_seconds=time.monotonic()-started,
         peak_bytes=torch.cuda.max_memory_allocated(),
         files={f.name: digest(f) for f in out.iterdir()}))
    print("complete", key, digest(out/"seal.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("paths", nargs=4, type=Path)
    args = parser.parse_args()
    run(args.model, *args.paths)
