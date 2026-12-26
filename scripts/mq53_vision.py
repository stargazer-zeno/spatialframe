"""Short frozen-model feature capture for MQ53, no answers or optimization.

python -B scripts/mq53_vision.py smoke|train q4|q8 ARCHIVE MODELS INPUT NEW
For train add --pilot PILOT. Supply a single assigned CUDA UUID.
An occupied device requires an explicitly authorized --share launch.
"""
import argparse
import os
from pathlib import Path
import time

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq34_vlm import processor, settings
from mq52_inputs import batch, NAMES
from mq52_pilot import extract, code as pilot_code
from mq52_review import diagnostics, summarize

INPUT = "5e07622b325860fce70b83c2db83a13f5039fa1dd06122e16cd90a2aa3312c8a"
WIDTH = {"q4": 2560, "q8": 4096}
CAP = {"q4": 11776, "q8": 19456}
RESERVE = 11264
MIB = 2**20


def code():
    here = Path(__file__).resolve().parent
    return pilot_code() | {n: digest(here/n) for n in ("mq53_vision.py", "mq53_inputs.py",
                       "mq52_review.py", "../reports/mq53_ground/protocol.md",
                       "../reports/mq53_ground/precision.md")}


def records(folder, key, mode):
    require(mode in ("smoke", "train") and digest(folder/"seal.json") == INPUT, "input seal")
    seal = load(folder/"seal.json")
    verify(folder, seal["files"])
    require(seal["code"] == code()["mq53_inputs.py"], "input code")
    rows = [r for r in load(folder/(key+".json")) if mode == "train" or r["pilot"]]
    pairs = [r for r in rows if r["uv"]]
    require((len(rows), len(pairs)) == ((40, 14) if mode == "smoke" else (609, 435)), "size")
    return rows, pairs


def check(table, pairs, standard_error):
    require(len(table) == len(pairs) and 0 <= standard_error <= .05, "standard path")
    pilot, changes = [], []
    for r, v in zip(pairs, table):
        met = diagnostics(v)
        if r["pilot"]:
            pilot.append(met)
        require(met["suffix_null"] <= .0001, "noncausal")
        if r["match"] == "missing":
            require(met["query_wrong"] <= .0001, "identity control")
        changes.append(met["query_wrong"])
    gate = summarize(pilot)
    require(gate["passed"], "pilot gate")
    return dict(gate=gate, median_change=float(np.median(changes)))


def replay(folder, key, mode, inputs, archive, pilot=None):
    rows, pairs = records(inputs, key, mode)
    cfg = settings(archive, key)
    seal = load(folder/"seal.json")
    expected = {"config.json", "slots.npy", "timing.json"}
    require(set(seal["files"]) == expected, "capture inventory")
    verify(folder, seal["files"])
    info = load(folder/"config.json")
    require(info["source"] == INPUT and info["code"] == code() and info["mode"] == mode and
            info["key"] == key and info["modes"] == list(NAMES) and
            info["dtype"] == "torch.bfloat16" and info["tower"] == "torch.float32" and info["ids"] == [r["i"] for r in pairs] and
            info["fallback"] == [r["i"] for r in rows if not r["uv"]] and
            all(info[k] == cfg[k] for k in ("model", "revision", "seed", "attention", "torch", "transformers")),
            "feature binding")
    table = np.load(folder/"slots.npy", allow_pickle=False)
    require(table.shape == (len(pairs), 4, 2, WIDTH[key]) and np.isfinite(table).all(), "bad slots")
    timing = load(folder/"timing.json")
    require([t["i"] for t in timing] == info["ids"] and [t["length"] for t in timing] ==
            [r["length"] for r in pairs] and seal["diagnostics"] ==
            check(table, pairs, seal["standard_error"]), "replay")
    if mode == "train":
        require(pilot and info["pilot"] == digest(pilot/"seal.json"), "pilot binding")
        prior = replay(pilot, key, "smoke", inputs, archive)
        keep = np.array([r["pilot"] for r in pairs])
        diff = np.linalg.norm(table[keep]-prior, axis=-1)/np.maximum(np.linalg.norm(prior, axis=-1), 1e-12)
        require(diff.max() <= .05, "smoke and train diverged")
    else:
        require(info["pilot"] is None, "unexpected pilot")
    return table


def guard(torch, floor):
    free = torch.cuda.mem_get_info()[0]//MIB
    require(free >= floor, "headroom lost")
    return free


def run(mode, key, archive, models, inputs, out, pilot=None, share=False):
    start = time.monotonic()
    import torch
    import transformers
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-") and
            torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "single assigned GPU")
    rows, pairs = records(inputs, key, mode)
    if mode == "train":
        require(pilot is not None, "pilot required")
        replay(pilot, key, "smoke", inputs, archive)
    else:
        require(pilot is None, "unexpected pilot")
    torch.set_num_threads(1)
    cfg = settings(archive, key)
    torch.manual_seed(cfg["seed"])
    pro = processor(models, cfg)
    initial = code()
    out.mkdir()
    free = guard(torch, CAP[key]+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP[key]*MIB/torch.cuda.mem_get_info()[1], 0)
    dump(out/"config.json", dict(source=INPUT, key=key, mode=mode, code=initial, share=share,
        dtype="torch.bfloat16", tower="torch.float32", modes=NAMES, ids=[r["i"] for r in pairs],
        fallback=[r["i"] for r in rows if not r["uv"]], initial_free_mib=free, cap_mib=CAP[key],
        device=torch.cuda.get_device_name(), uuid=os.environ["CUDA_VISIBLE_DEVICES"],
        pid=os.getpid(), host=os.uname().nodename, pilot=digest(pilot/"seal.json") if pilot else None,
        torch=torch.__version__, transformers=transformers.__version__,
        **{k: cfg[k] for k in ("model", "revision", "seed", "attention")}))
    cls = (transformers.Qwen3_5ForConditionalGeneration if key == "q4"
           else transformers.AutoModelForImageTextToText)
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda:0"}).eval().model
    # Keep local Qwen decoder in BF16. Stabilize image batch-size changes.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.visual.float()
    print("loaded", key, mode, guard(torch, RESERVE), flush=True)
    timing = []
    table = np.lib.format.open_memmap(out/"slots.npy", mode="w+", dtype=np.float64,
                                      shape=(len(pairs), 4, 2, WIDTH[key]))
    with torch.inference_mode():
        for n, r in enumerate(pairs):
            data = batch(pro, r)
            require(data["input_ids"].shape[1] == r["length"], "input length")
            before = guard(torch, RESERVE)
            begin = time.monotonic()
            slots, err = extract(model, key, {k: v.to("cuda") for k, v in data.items()}, r, n == 0)
            torch.cuda.synchronize()
            seconds = time.monotonic()-begin
            if n == 0:
                standard = err
            table[n] = slots
            after = guard(torch, RESERVE)
            pause = max(.25, 5*seconds) if share else 0
            timing.append(dict(i=r["i"], length=r["length"], seconds=seconds, pause=pause,
                               min_free_mib=min(before, after)))
            if n % 20 == 0 or n+1 == len(pairs):
                table.flush()
                print(n+1, len(pairs), "elapsed", round(time.monotonic()-start, 2),
                      "free", after, "peak", torch.cuda.max_memory_allocated()//MIB, flush=True)
            if pause:
                time.sleep(pause)
    table.flush()
    dump(out/"timing.json", timing)
    diag = check(table, pairs, standard)
    require(initial == code(), "code changed")
    dump(out/"seal.json", dict(files={p.name: digest(p) for p in out.iterdir()},
        diagnostics=diag, total_seconds=time.monotonic()-start, standard_error=standard,
        peak_bytes=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved()))
    replay(out, key, mode, inputs, archive, pilot)
    print("verified", diag, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "train"])
    parser.add_argument("key", choices=WIDTH)
    for name in ("archive", "models", "inputs", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--share", action="store_true")
    run(**vars(parser.parse_args()))
