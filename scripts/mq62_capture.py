"""Frozen MQ62 responses, with a mandatory four-pair preflight and repeat.

python -B scripts/mq62_capture.py q4|q8 JOBS MQ8 MODELS NEW
Expose one idle CUDA UUID. Saves private scores, projection and last states.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
from mq8_data import digest, dump, read
from mq16_fit import require, load
from mq23_transfer import verify
from mq34_vlm import processor, settings
from mq53_vision import guard, MIB, RESERVE, CAP, WIDTH
from mq33_inputs import image
from mq57_capture import batch

ARMS = ("direct",)
JOBS = "70b94f370395b3672dd2fc1015e347c5bb4fa0aa8fed48ab8e855ae1269de69a"


def code():
    base = Path(__file__).parent
    return {p: digest(base/p) for p in (
        "mq62_capture.py", "mq62_views.py", "mq16_features.py", "mq33_inputs.py",
        "mq57_capture.py", "mq34_vlm.py", "mq34_views.py", "mq53_vision.py",
        "../reports/mq62_privileged/protocol.md")}


def views(path):
    require(digest(path) == JOBS, "binding")
    rows = load(path)
    require(len(rows) == 240 and all(set(r) == {"name", "sha", "size", "texts"} and
            len(r["texts"]) == 2 and r["texts"][0] != r["texts"][1] for r in rows), "input fields")
    return rows


def inputs(r):
    im = image(r)
    stamp = sha256(im.tobytes()).hexdigest()
    return [(im, t) for t in r["texts"]], [[stamp, sha256(t.encode()).hexdigest()] for t in r["texts"]]


def check(row, i, stamps):
    a = np.array(row["scores"])
    n = np.asarray(row["tokens"])
    require(row["i"] == i and row["stamp"] == stamps and a.shape == (2, 10) and
            n.shape == (2,) and min(n) > 0 and
            np.isfinite(a).all() and row["free"] >= RESERVE, "response integrity")
    return a


def replay(folder, blind, archive, key):
    seal = load(folder/"seal.json")
    require(set(seal["files"]) == {"states.npy", "projection.npy", "config.json", "scores.jsonl",
                                   "pilot.jsonl"}, "archive")
    verify(folder, seal["files"])
    cfg = settings(archive, key)
    rec = load(folder/"config.json")
    require(rec["code"] == code() and rec["source"] == digest(blind)
            and rec["arms"] == list(ARMS) and rec["key"] == key and
            all(cfg[k] == rec[k] for k in ("seed", "model", "revision", "pixels", "ids", "attention",
                                           "python", "torch", "transformers", "dtype")), "version")
    pilot = read(folder/"pilot.jsonl")
    require(len(pilot) == 4, "pilot length")
    data = []
    for i, (r, row) in enumerate(zip(views(blind), read(folder/"scores.jsonl"), strict=True)):
        _, stamp = inputs(r)
        scores = check(row, i, stamp)
        if i < 4:
            np.testing.assert_array_equal(scores, check(pilot[i], i, stamp))
        data.append(scores)
    return np.stack(data)


def run(key, blind, archive, models, out):
    import torch
    import transformers
    start = time.monotonic()
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-") and
            torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "GPU selection")
    rows = views(blind)
    cfg = settings(archive, key)
    require(cfg["attention"] == "sdpa" and cfg["dtype"] == "bfloat16", "precision")
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    pro = processor(models, cfg)
    free = guard(torch, CAP[key]+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP[key]*MIB/torch.cuda.mem_get_info()[1], 0)
    out.mkdir()
    initial = code()
    dump(out/"config.json", dict(key=key, arms=list(ARMS), source=digest(blind),
         code=initial, initial_free_mib=free, cap_mib=CAP[key], pid=os.getpid(),
         device=torch.cuda.get_device_name(), uuid=os.environ["CUDA_VISIBLE_DEVICES"],
         host=os.uname().nodename, **{k: cfg[k] for k in ("model", "revision", "seed", "ids",
               "attention", "pixels", "dtype", "torch", "transformers", "python", "cuda")}))
    cls = (transformers.Qwen3_5ForConditionalGeneration if key == "q4"
           else transformers.AutoModelForImageTextToText)
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    params = model.get_output_embeddings().weight[cfg["ids"]].float().detach()
    np.save(out/"projection.npy", params.cpu().numpy(), allow_pickle=False)
    table = np.lib.format.open_memmap(out/"states.npy", dtype=np.float32, mode="w+",
                                      shape=(len(rows), 2, WIDTH[key]))
    print("ready", key, guard(torch, RESERVE), flush=True)
    pilots = []
    with torch.inference_mode():
        for file, count in (("pilot.jsonl", 4), ("scores.jsonl", len(rows))):
            with (out/file).open("x") as f:
                for i, r in enumerate(rows[:count]):
                    items, stamps = inputs(r)
                    row = dict(i=i, stamp=stamps, free=guard(torch, RESERVE), scores=[], tokens=[], seconds=0.)
                    pack = batch(pro, items)
                    ids = pack["input_ids"]
                    require(pack["attention_mask"][:, -1].all() and not torch.equal(ids[0], ids[1]),
                            "prompt drift")
                    row["tokens"] = pack["attention_mask"].sum(1).tolist()
                    now = time.monotonic()
                    h = model.model(**pack.to("cuda"), use_cache=False).last_hidden_state[:, -1].float()
                    row["scores"] = (h @ params.T).cpu().tolist()
                    if file == "scores.jsonl":
                        table[i] = h.cpu().numpy()
                    del h, pack
                    torch.cuda.synchronize()
                    row["seconds"] = time.monotonic()-now
                    row["free"] = min(row["free"], guard(torch, RESERVE))
                    s = check(row, i, stamps)
                    if file == "pilot.jsonl":
                        pilots.append(s)
                    elif i < 4:
                        np.testing.assert_array_equal(s, pilots[i])
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    if i+1 in (4, count) or (i+1) % 50 == 0:
                        print(file, i+1, row["free"], flush=True)
    table.flush()
    del table
    require(code() == initial, "code changed")
    dump(out/"seal.json", dict(seconds=time.monotonic()-start,
        peak_mib=torch.cuda.max_memory_allocated()/MIB, files={k: digest(out/k) for k in
        ("config.json", "projection.npy", "states.npy", "pilot.jsonl", "scores.jsonl")}))
    print("sealed", key, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key", choices=("q4", "q8"))
    for k in ("blind", "archive", "models", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
