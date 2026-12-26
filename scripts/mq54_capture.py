"""MQ54 frozen BF16 readout under controlled changes of question content.

python -B scripts/mq54_capture.py smoke|train q4|q8 BASE ARCHIVE MODELS GRID INPUT NEW
GRID is the MQ51 capture, INPUT the MQ53 input. For train add --pilot PILOT_RUN.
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
from mq30_data import plan
from mq34_views import specifications, fingerprint
from mq34_vlm import settings, processor, batch
from mq51_audit import GRID
from mq52_inputs import norm
from mq53_vision import records, INPUT, WIDTH, guard, CAP, RESERVE, MIB

ARMS = ("Q", "W", "N", "echo")


def source():
    here = Path(__file__).resolve().parent
    names = ("mq54_capture.py", "mq34_views.py", "mq34_vlm.py", "mq16_features.py",
             "mq31_chains.py", "mq8_vlm.py", "mq33_inputs.py", "mq53_vision.py",
             "mq30_data.py", "../reports/mq54_content/protocol.md")
    return {k: digest(here/k) for k in names}


def design(record, part, xy, wrong):
    """Return four ordered batches. The repeated questions have no markers."""
    q = record["question"]
    require(part in ("hand", "foot", "leg") and q and wrong and xy, "missing stimulus")
    def build(text, marks):
        specs, _ = specifications(dict(question=text, options=record["options"]), part,
                                  {"pair": xy} if marks else {})
        return specs
    qwn = [build(s, True) for s in (q, wrong, f"Which {part}?")]
    echo = [s for text in (q, wrong) for s in build(text+"\n"+text, False)]
    require(all(len(g) == 4 for g in qwn+[echo]), "batch shape")
    return qwn+[echo]


def jobs(base, grid, inputs, key, mode):
    require(digest(grid/"seal.json") == GRID, "grid fingerprint")
    verify(grid, load(grid/"seal.json")["files"])
    geometry = load(grid/"grid.json")
    rows, _ = records(inputs, key, "train")
    public, idx, fold, parts = plan(base)
    require(len(geometry) == len(rows) == 609, "population")
    result = []
    for g, r in zip(geometry, rows, strict=True):
        i, j, photo = r["i"], r["donor"], r["photo"]
        rec = public[i]
        require(i == g["i"] and rec["name"] == photo["name"] and rec["question"] == r["question"]
                and rec["sha"] == g["sha"] == photo["sha"] and photo["size"] == g["size"]
                and r["part"] == g["part"] == parts[i] and r["pilot"] == g["pilot"]
                and bool(g["xy"]) == bool(r["uv"]) and r["fold"] == fold[i], "alignment")
        if not g["xy"] or (mode == "smoke" and not r["pilot"]):
            continue
        wrong = rec["question"] if j is None else public[j]["question"]
        require((j is None and r["match"] == "missing") or (j is not None and
                idx[i]["group"] != idx[j]["group"] and public[j]["sha"] != photo["sha"]
                and norm(wrong) != norm(rec["question"]) and fold[i] == fold[j]
                and parts[i] == parts[j]), "donor")
        groups = design(rec, g["part"], g["xy"], wrong)
        stamp = [[fingerprint(i, s) for s in group] for group in groups]
        result.append((i, photo, groups, stamp))
    require(len({v[0] for v in result}) == len(result) == (14 if mode == "smoke" else 435),
            "job count")
    return result


def check(data, reqs):
    require(len(data) == len(reqs), "incomplete capture")
    scores = []
    for row, (i, _, _, expected) in zip(data, reqs, strict=True):
        s = np.asarray(row["scores"], dtype=float)
        sizes = np.asarray(row["tokens"])
        require(i == row["i"] and row["stamp"] == expected and s.shape == (4, 4, 10)
                and np.isfinite(s).all() and sizes.shape == (4, 4) and (sizes > 0).all()
                and row["free"] >= RESERVE, "logit record")
        scores.append(s)
    return np.stack(scores)


def replay(path, reqs, key, mode, cfg, pilot=None):
    seal = load(path/"seal.json")
    require(set(seal["files"]) == {"scores.jsonl", "config.json"}, "archive fields")
    verify(path, seal["files"])
    meta = load(path/"config.json")
    require(meta["grid"] == GRID and meta["input"] == INPUT and meta["key"] == key
            and meta["mode"] == mode and meta["source"] == source()
            and meta["pilot"] == (digest(pilot/"seal.json") if pilot else None)
            and (mode == "train") == bool(pilot) and meta["arms"] == list(ARMS)
            and all(meta[k] == cfg[k] for k in ("model", "revision", "seed", "ids", "attention",
                                                "dtype", "torch", "transformers")), "binding")
    with (path/"scores.jsonl").open() as f:
        return check([json.loads(s) for s in f], reqs)


def run(mode, key, base, archive, models, grid, inputs, out, pilot=None, share=False):
    start = time.monotonic()
    import torch
    import transformers
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
            and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "single GPU")
    require(bool(pilot) == (mode == "train"), "pilot required before full capture")
    cfg = settings(archive, key)
    require(cfg["attention"] == "sdpa" and cfg["dtype"] == "bfloat16", "precision")
    initial = source()
    requests = jobs(base, grid, inputs, key, mode)
    if pilot:
        replay(pilot, jobs(base, grid, inputs, key, "smoke"), key, "smoke", cfg)
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    pro = processor(models, cfg)
    free = guard(torch, CAP[key]+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP[key]*MIB/torch.cuda.mem_get_info()[1], 0)
    out.mkdir()
    dump(out/"config.json", dict(key=key, mode=mode, arms=list(ARMS), input=INPUT, grid=GRID,
         source=initial, share=share, initial_free_mib=free, cap_mib=CAP[key], pid=os.getpid(),
         device=torch.cuda.get_device_name(), uuid=os.environ["CUDA_VISIBLE_DEVICES"],
         host=os.uname().nodename, pilot=digest(pilot/"seal.json") if pilot else None,
         **{k: cfg[k] for k in ("model", "revision", "seed", "ids", "attention", "pixels",
                                 "dtype", "torch", "transformers", "python", "cuda")}))
    cls = (transformers.Qwen3_5ForConditionalGeneration if key == "q4"
           else transformers.AutoModelForImageTextToText)
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    params = model.get_output_embeddings().weight[cfg["ids"]].float().detach()
    print("ready", key, mode, guard(torch, RESERVE), flush=True)
    with torch.inference_mode(), (out/"scores.jsonl").open("x") as f:
        for n, (i, photo, groups, stamp) in enumerate(requests, 1):
            row = dict(i=i, stamp=stamp, free=guard(torch, RESERVE), scores=[], tokens=[],
                       forward=0., pause=0.)
            for group in groups:
                inputs4 = batch(pro, [(i, photo, spec) for spec in group])
                row["tokens"].append(inputs4["attention_mask"].sum(1).tolist())
                row["free"] = min(row["free"], guard(torch, RESERVE))
                begin = time.monotonic()
                hidden = model.model(**inputs4.to("cuda"), use_cache=False).last_hidden_state[:, -1].float()
                v = (hidden @ params.T).cpu().tolist()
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
    require(initial == source(), "source changed")
    dump(out/"seal.json", dict(files={k: digest(out/k) for k in ("config.json", "scores.jsonl")},
         seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/MIB,
         reserved_mib=torch.cuda.max_memory_reserved()/MIB))
    scores = replay(out, requests, key, mode, cfg, pilot)
    print("sealed", scores.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train"))
    parser.add_argument("key", choices=WIDTH)
    for arg in ("base", "archive", "models", "grid", "inputs", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--share", action="store_true")
    run(**vars(parser.parse_args()))
