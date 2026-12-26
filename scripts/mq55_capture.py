"""MQ55 same-question BF16 responses to pure translations of paired rings.

python -B scripts/mq55_capture.py smoke|train q4|q8 BASE ARCHIVE MODELS GRID INPUT MAP NEW
GRID is the MQ51 capture, INPUT the MQ53 input, MAP the MQ55 layout. For train add --pilot PILOT_RUN.
One allocated GPU only. Use --share for an authorized low-duty shared device.
No answer labels, pose signs, fitted parameters or other photos enter a prompt.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq34_views import fingerprint
from mq34_vlm import settings, processor, batch
from mq51_audit import GRID
from mq53_vision import INPUT, WIDTH, guard, CAP, RESERVE, MIB
from mq54_capture import jobs as previous, source as old_source
from mq55_geometry import translate

MAP = "3697241e843d088ae3d4bd3712156f6368a42f78f250d4ea015edfeef0b58342"
ARMS = ("Q", "W")


def source():
    here = Path(__file__).resolve().parent
    names = ("mq55_capture.py", "mq55_geometry.py", "../reports/mq55_shift/protocol.md")
    return old_source() | {k: digest(here/k) for k in names}


def placement(group, dy):
    require(len(group) == 4 and dy and isinstance(dy, int), "invalid translation")
    correct = group[2:]
    pts = correct[0][2]
    require([s[3] for s in correct] == [0, 1] and correct[1][2] == pts
            and correct[0][1] == correct[1][1], "unpaired colors")
    return correct+[(name+"_moved", prompt, translate(xy, dy), j) for name, prompt, xy, j in correct]


def jobs(base, grid, inputs, layout, key, mode):
    require(digest(layout/"seal.json") == MAP, "layout version")
    seal = load(layout/"seal.json")
    require(seal["source"] == source()["mq55_geometry.py"] and seal["grid"] == GRID, "geometry")
    verify(layout, seal["files"])
    shifts = {r["i"]: r["dy"] for r in load(layout/"rows.json")}
    result = []
    for i, photo, old, _ in previous(base, grid, inputs, key, mode):
        if not shifts[i]:
            continue
        groups = [placement(g, shifts[i]) for g in old[:2]]
        stamp = [[fingerprint(i, s) for s in group] for group in groups]
        result.append((i, photo, groups, stamp))
    require(len(result) == (12 if mode == "smoke" else 404), "job count")
    return result


def check(data, reqs):
    require(len(data) == len(reqs), "incomplete capture")
    scores = []
    for row, (i, _, _, expected) in zip(data, reqs, strict=True):
        s = np.asarray(row["scores"], dtype=float)
        sizes = np.asarray(row["tokens"])
        require(i == row["i"] and row["stamp"] == expected and s.shape == (2, 4, 10)
                and np.isfinite(s).all() and sizes.shape == (2, 4) and (sizes == sizes[:, :1]).all() and (sizes > 0).all()
                and row["free"] >= RESERVE, "logit record")
        scores.append(s)
    return np.stack(scores)


def replay(path, reqs, key, mode, cfg, pilot=None):
    seal = load(path/"seal.json")
    require(set(seal["files"]) == {"scores.jsonl", "config.json", "states.npy", "projection.npy"}, "archive fields")
    verify(path, seal["files"])
    meta = load(path/"config.json")
    require(meta["grid"] == GRID and meta["input"] == INPUT and meta["key"] == key
            and meta["mode"] == mode and meta["source"] == source()
            and meta["pilot"] == (digest(pilot/"seal.json") if pilot else None)
            and (mode == "train") == bool(pilot) and meta["arms"] == list(ARMS)
            and all(meta[k] == cfg[k] for k in ("model", "revision", "seed", "ids", "attention",
                                                "dtype", "torch", "transformers")), "binding")
    require(meta["layout"] == MAP, "wrong control")
    with (path/"scores.jsonl").open() as f:
        return check([json.loads(s) for s in f], reqs)


def run(mode, key, base, archive, models, grid, inputs, layout, out, pilot=None, share=False):
    start = time.monotonic()
    import torch
    import transformers
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
            and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "single GPU")
    require(bool(pilot) == (mode == "train"), "pilot required before full capture")
    cfg = settings(archive, key)
    require(cfg["attention"] == "sdpa" and cfg["dtype"] == "bfloat16", "precision")
    initial = source()
    requests = jobs(base, grid, inputs, layout, key, mode)
    if pilot:
        replay(pilot, jobs(base, grid, inputs, layout, key, "smoke"), key, "smoke", cfg)
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    pro = processor(models, cfg)
    free = guard(torch, CAP[key]+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP[key]*MIB/torch.cuda.mem_get_info()[1], 0)
    out.mkdir()
    dump(out/"config.json", dict(key=key, mode=mode, arms=list(ARMS), input=INPUT, grid=GRID,
         source=initial, layout=MAP, share=share, initial_free_mib=free, cap_mib=CAP[key], pid=os.getpid(),
         device=torch.cuda.get_device_name(), uuid=os.environ["CUDA_VISIBLE_DEVICES"],
         host=os.uname().nodename, pilot=digest(pilot/"seal.json") if pilot else None,
         **{k: cfg[k] for k in ("model", "revision", "seed", "ids", "attention", "pixels",
                                 "dtype", "torch", "transformers", "python", "cuda")}))
    cls = (transformers.Qwen3_5ForConditionalGeneration if key == "q4"
           else transformers.AutoModelForImageTextToText)
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    params = model.get_output_embeddings().weight[cfg["ids"]].float().detach()
    np.save(out/"projection.npy", params.cpu().numpy(), allow_pickle=False)
    table = np.lib.format.open_memmap(out/"states.npy", dtype=np.float32, mode="w+",
                                      shape=(len(requests), 2, 4, WIDTH[key]))
    print("ready", key, mode, guard(torch, RESERVE), flush=True)
    with torch.inference_mode(), (out/"scores.jsonl").open("x") as f:
        for n, (i, photo, groups, stamp) in enumerate(requests, 1):
            row = dict(i=i, stamp=stamp, free=guard(torch, RESERVE), scores=[], tokens=[],
                       forward=0., pause=0.)
            for k, group in enumerate(groups):
                inputs4 = batch(pro, [(i, photo, spec) for spec in group])
                tokens = inputs4["input_ids"]
                require(torch.equal(tokens, tokens[:1].expand_as(tokens)), "prompt drift")
                row["tokens"].append(inputs4["attention_mask"].sum(1).tolist())
                row["free"] = min(row["free"], guard(torch, RESERVE))
                begin = time.monotonic()
                hidden = model.model(**inputs4.to("cuda"), use_cache=False).last_hidden_state[:, -1].float()
                v = (hidden @ params.T).cpu().tolist()
                table[n-1, k] = hidden.cpu().numpy()
                del inputs4, hidden
                torch.cuda.synchronize()
                seconds = time.monotonic()-begin
                row["scores"].append(v)
                row["free"] = min(row["free"], guard(torch, RESERVE))
                pause = max(.25, 5*seconds) if share else 0
                row["forward"] += seconds
                row["pause"] += pause
                if pause:
                    time.sleep(pause)
            check([row], [(i, photo, groups, stamp)])
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            if n == 1 or n % 10 == 0 or n == len(requests):
                print(n, len(requests), "seconds", round(time.monotonic()-start, 2),
                      "free", row["free"], "peak", torch.cuda.max_memory_allocated()//MIB, flush=True)
    table.flush()
    require(np.isfinite(table).all(), "invalid last state")
    require(initial == source(), "source changed")
    dump(out/"seal.json", dict(files={k: digest(out/k) for k in ("config.json", "scores.jsonl", "states.npy", "projection.npy")},
         seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/MIB,
         reserved_mib=torch.cuda.max_memory_reserved()/MIB))
    scores = replay(out, requests, key, mode, cfg, pilot)
    print("sealed", scores.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train"))
    parser.add_argument("key", choices=WIDTH)
    for arg in ("base", "archive", "models", "grid", "inputs", "layout", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--share", action="store_true")
    run(**vars(parser.parse_args()))
