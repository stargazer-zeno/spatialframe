"""Single-device MQ99 pilot and paired capture. No QA labels are read.

python -B scripts/mq99_capture.py MQ91_RUN PREP_DIR MODEL_DIR NEW_DIR
Runs seven pilot questions, verifies both output paths and seals full raw data.
"""
from importlib.metadata import version
from pathlib import Path
import json
import sys
import time

import numpy as np

from mq8_data import digest, dump, read
from mq33_inputs import image
from mq77_inputs import load, seal
from mq77_policy import require
from mq91_backend import (local_model, tokenizer, text_ids, tensors, message, read_last,
                          REVISION, SEED, CONTEXT, TOKENS)
from mq91_views import pictures
from mq99_design import PLAN, PREV, code, fingerprint, population, specs

from mq99_wire import READY, token_key

WIRE = "573382098ed445472f2ac3014bfdc79003fd6ec7f98927ddcfb45e56e5f22935"


def inputs(root, ready):
    meta = seal(ready, READY)
    require(meta["code"] == code(()) and meta["plan"] == PLAN and meta["mq91"] == PREV,
            "preflight version")
    rows, full, small = population(root)
    items = load(ready/"tasks.json")
    require([d["j"] for d in items] == full, "manifest order")
    wire = ready.parent/"wire"
    wm = seal(wire, WIRE)
    require(wm["ready"] == READY and wm["code"] == code(("mq99_wire",)), "token version")
    keys = load(wire/"ids.json")
    return rows, {d["j"]: dict(d, ids=keys[str(d["j"])]) for d in items}, small


def batch_size(length):
    require(256 < length < 4096, "context")
    return 8 if 8*length <= 16384 else 4


def pilot_start(index):
    """Cycle through both paint slots and both answer orientations."""
    return 2*(index % 4)


def pilot_check(model, px, seqs, batched, start):
    """Verify one input per arm against a native single-sequence call."""
    import torch
    checks = []
    for at in (start, start+1):
        ids = torch.tensor([seqs[at]], device="cuda")
        mask = torch.ones_like(ids)
        pos = mask.cumsum(1)-1
        native = model(pixel_values=px, input_ids=ids, attention_mask=mask,
                       position_ids=pos, image_flags=mask.new_ones((len(px), 1)),
                       use_cache=False, return_dict=True).logits[0, -1, TOKENS].float()
        vis = model.extract_feature(px).reshape(1, len(px)*256, 4096)
        single = read_last(model, ids, mask, pos, [0], vis)[0]
        d, b = [float((z-native).abs().max()) for z in (single, batched[at])]
        require(d <= .25 and b <= 1., "native drift "+str((d, b)))
        checks.append(dict(at=at, single=d, batch=b, native_ab=native[:2].tolist(),
                           sign_changed=bool((native[1]-native[0]).sign() !=
                                             (batched[at, 1]-batched[at, 0]).sign())))
    return checks


def forward(model, tok, images, jobs, task, pilot_index):
    import torch
    n, length = task["tiles"], task["length"]
    pixels = tensors(images)
    require(len(pixels) == 2*n, "tiles")
    seqs = [text_ids(tok, model.conv_template, req[1], n) for _, _, req in jobs]
    require(len(seqs) == 8 and all(len(s) == length and s.count(CONTEXT) == n*256
                                   for s in seqs), "text layout")
    require(token_key(seqs) == task["ids"], "actual token IDs")
    if pilot_index is not None:
        for seq, (_, _, req) in zip(seqs, jobs, strict=True):
            require(seq == tok.encode(message(model.conv_template, req[1], n)), "image expansion")
    vis = model.extract_feature(pixels)
    require(tuple(vis.shape) == (2*n, 256, 4096), "vision shape")
    vis = vis.reshape(2, n*256, 4096)
    outputs, size = [], batch_size(length)
    for k in range(0, 8, size):
        ids = torch.tensor(seqs[k:k+size], device="cuda")
        mask = torch.ones_like(ids)
        slots = [s for _, s, _ in jobs[k:k+size]]
        outputs.append(read_last(model, ids, mask, mask.cumsum(1)-1, slots, vis))
    scores = torch.cat(outputs)
    require(tuple(scores.shape) == (8, 10) and bool(scores.isfinite().all()), "raw shape")
    checks = []
    if pilot_index is not None:
        start = pilot_start(pilot_index)
        slot = jobs[start][1]
        checks = pilot_check(model, pixels[slot*n:(slot+1)*n], seqs, scores, start)
    return dict(logits=scores[:, :2].tolist(), batches=len(outputs), checks=checks)


def validate(item, row, task, pilot_index=None):
    jobs = specs(row)
    require(item["i"] == row["i"] and item["task"] == task and
            item["keys"] == [k for k, _, _ in jobs], "row or axis")
    require(item["batches"] == 8//batch_size(task["length"]) and
            len(item["checks"]) == 2*int(pilot_index is not None), "pilot or costs")
    z = np.asarray(item["logits"], dtype=float)
    require(z.shape == (8, 2) and np.isfinite(z).all(), "missing logits")
    for i, v in enumerate(item["checks"]):
        at = pilot_start(pilot_index)+i
        require(v["at"] == at, "pilot slot")
        other = np.asarray(v["native_ab"])
        require(other.shape == (2,) and 0 <= v["single"] <= .25 and
                np.max(np.abs(other-z[at])) <= v["batch"] <= 1. and
                v["sign_changed"] == bool(np.sign(np.diff(other)[0]) != np.sign(np.diff(z[at])[0])),
                "pilot record")
    return z


def execute(root, ready, iv, out):
    import torch
    rows, tasks, small = inputs(root, ready)
    pins = code(("mq99_wire", "mq99_capture"))
    out.mkdir()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    tok, model = tokenizer(iv), local_model(iv)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-started
    print("loaded", REVISION, round(elapsed, 3), flush=True)
    old = {}
    for mode in ("pilot", "capture"):
        pilot = mode == "pilot"
        ids = small if pilot else list(tasks)
        dest = out/mode
        dest.mkdir()
        start = time.monotonic()
        drift, calls = [], 0
        with torch.inference_mode(), (dest/"raw.jsonl").open("x") as stream:
            for n, j in enumerate(ids, 1):
                r, t = rows[j], tasks[j]
                jobs = specs(r)
                views = pictures(image(r["photo"]), jobs)
                require(fingerprint(jobs, views) == t["key"], "pixels or prompt changed")
                pilot_index = n-1 if pilot else None
                z = forward(model, tok, views, jobs, t, pilot_index)
                rec = dict(i=r["i"], task=t, keys=[k for k, _, _ in jobs], **z)
                a = validate(rec, r, t, pilot_index)
                if j in old:
                    err = float(np.max(np.abs(old[j]-a)))
                    require(err <= .25, "pilot repetition")
                    drift.append(err)
                calls += z["batches"]
                print(json.dumps(rec, allow_nan=False), file=stream, flush=True)
                if pilot or n % 20 == 0 or n in (1, len(ids)):
                    print(mode, n, "inputs", 8*n, "seconds", round(time.monotonic()-start, 2),
                          "MiB", int(torch.cuda.max_memory_allocated()/2**20), flush=True)
        require((pilot or len(drift) == len(small)) and pins == code(("mq99_wire", "mq99_capture")),
                "replication or source")
        metrics = dict(inputs=8*len(ids), batches=calls, views=2*len(ids),
                       pilot_native_calls=2*len(ids) if pilot else 0,
                       pilot_single_calls=2*len(ids) if pilot else 0,
                       tiles=2*sum(tasks[j]["tiles"] for j in ids),
                       tokens=8*sum(tasks[j]["length"] for j in ids),
                       seconds=round(time.monotonic()-start, 3), loading=round(elapsed, 3),
                       peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1),
                       device=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                       versions={k:version(k) for k in ("torch", "transformers", "torchvision",
                                                          "timm", "numpy", "pillow", "accelerate")},
                       pilot_max=max(drift, default=None))
        dump(dest/"seal.json", dict(plan=PLAN, prepared=READY, mode=mode, metrics=metrics,
                                    model=REVISION, seed=SEED, code=pins,
                                    pilot=None if pilot else digest(out/"pilot/seal.json"),
                                    files={"raw.jsonl":digest(dest/"raw.jsonl")}))
        print(dest/"seal.json", metrics, flush=True)
        if pilot:
            seal(dest, digest(dest/"seal.json"))
            small_rows = read(dest/"raw.jsonl")
            require([r["task"]["j"] for r in small_rows] == small, "pilot order")
            old = {j:validate(v, rows[j], tasks[j], small.index(j)) for j, v in zip(small, small_rows)}


if __name__ == "__main__":
    execute(*map(Path, sys.argv[1:]))
