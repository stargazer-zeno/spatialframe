"""Run the 40-question MQ52 engineering pilot, without labels or fitting.

python -B scripts/mq52_pilot.py cpu|cuda q4|q8 ARCHIVE MODELS INPUTS NEW
CPU is for a time-limited interface test on the assigned compute node only.
The caller selects one idle GPU for cuda. One immutable directory per invocation.
"""
import argparse
import os
from pathlib import Path
import resource
import time

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq34_vlm import processor, settings
from mq51_pool import pool
from mq52_inputs import batch, NAMES

INPUT = "e0d388aeb15dc0d9e37fb40c9a1c1fd2817946fbb9b8b5eef0c723f7e97aeeaf"


def inspect_positions(rope, pos, grid):
    h, w = grid
    require(rope.ndim == 3 and rope.shape[:2] == (3, 4) and
            np.array_equal(pos, np.arange(pos[0], pos[0]+h*w)), "missing visual span")
    ref = np.stack([np.zeros(h*w, dtype=int), np.repeat(np.arange(h), w),
                    np.tile(np.arange(w), h)]) + pos[0]
    require((rope[:, :, pos] == ref[:, None, :]).all(), "visual coordinate order")


def read_slots(hidden, mask, r):
    size = int(np.prod(r["grid"]))
    x = hidden[mask].view(4, size, -1).float().cpu().numpy()
    return np.stack([pool(feat, r["uv"], r["grid"]) for feat in x])


def compare(a, b):
    require(a.shape == b.shape and a.shape[:2] == (4, 2), "reference shape")
    return float(np.max(np.linalg.norm(a-b, axis=-1)/np.maximum(np.linalg.norm(b, axis=-1), 1e-12)))


def extract(model, key, data, r, check):
    """Reuse only the image tower. Compare against the unmodified multimodal forward."""
    import torch
    ids, grid, pixels, attention, types = (data[k] for k in
        ("input_ids", "image_grid_thw", "pixel_values", "attention_mask", "mm_token_type_ids"))
    vis = model.get_image_features(pixels, grid, return_dict=True)
    x, = vis.pooler_output
    mask = ids == model.config.image_token_id
    require(mask.shape[0] == 4 and torch.equal(mask, types.bool()) and
            torch.equal(mask, mask[:1].expand_as(mask)) and
            x.shape[0] == int(np.prod(r["grid"])), "visual insertion count")
    embeds = model.get_input_embeddings()(ids)
    repeats = x.to(embeds.dtype).repeat(4, 1)
    embeds[mask] = repeats
    require(torch.equal(embeds[mask], repeats), "insertion order")
    rope = model.compute_3d_position_ids(input_ids=ids, inputs_embeds=embeds,
        image_grid_thw=grid.repeat(4, 1), attention_mask=attention, mm_token_type_ids=types)
    inspect_positions(rope.cpu().numpy(), torch.where(mask[0])[0].cpu().numpy(), r["grid"])
    extra = {}
    deep = getattr(vis, "deepstack_features", None)
    if key == "q8":
        require(deep is not None and len(deep) == 3 and
                all(layer.shape == x.shape for layer in deep), "deep visual features")
        extra = dict(visual_pos_masks=mask, deepstack_visual_embeds=[v.repeat(4, 1) for v in deep])
    else:
        require(deep is None, "unexpected vision injections")
    hidden = model.language_model(inputs_embeds=embeds, position_ids=rope, attention_mask=attention,
                                  use_cache=False, return_dict=True, **extra).last_hidden_state
    slots = read_slots(hidden, mask, r)
    err = None
    if check:
        ref = model(input_ids=ids, pixel_values=pixels.repeat(4, 1), image_grid_thw=grid.repeat(4, 1),
                    mm_token_type_ids=types, attention_mask=attention, return_dict=True,
                    use_cache=False).last_hidden_state
        err = compare(slots, read_slots(ref, mask, r))
        print("maximum slot error", err, flush=True)
        require(err <= (.001 if hidden.dtype == torch.float32 else .05), "standard forward differs")
    return slots, err


def code():
    here = Path(__file__).resolve().parent
    return {n: digest(here/n) for n in ("mq52_pilot.py", "mq52_inputs.py", "mq51_pool.py",
        "mq51_audit.py", "mq34_vlm.py", "../reports/mq52_query/protocol.md")}


def rows_for(inputs, key):
    require(digest(inputs/"seal.json") == INPUT, "unknown pilot")
    seal = load(inputs/"seal.json")
    verify(inputs, seal["files"])
    require(seal["code"] == digest(Path(__file__).with_name("mq52_inputs.py")), "input drift")
    rows = [r for r in load(inputs/(key+".json")) if r["pilot"]]
    require(len(rows) == 40 and sum(bool(r["uv"]) for r in rows) == 14, "pilot scope")
    return rows


def run(device, key, archive, models, inputs, out):
    start = time.monotonic()
    import torch
    import transformers
    cuda = device == "cuda"
    if cuda:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.device_count() == 1
                and torch.cuda.is_bf16_supported(), "select one idle GPU")
    else:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.nice(0) >= 10, "CPU pilot priority")
    torch.set_num_threads(2 if cuda else 8)
    torch.set_num_interop_threads(1)
    dtype = torch.bfloat16 if cuda else torch.float32
    initial = code()
    rows = rows_for(inputs, key)
    cfg = settings(archive, key)
    pro = processor(models, cfg)
    torch.manual_seed(cfg["seed"])
    out.mkdir()
    dump(out/"config.json", dict(code=initial, device=device, dtype=str(dtype), model=cfg["model"],
        source=INPUT, revision=cfg["revision"], seed=cfg["seed"], processor=digest(archive/key/"config.json"),
        threads=torch.get_num_threads(), torch=torch.__version__, transformers=transformers.__version__,
        pid=os.getpid(), host=os.uname().nodename, modes=NAMES, attention="sdpa",
        fallback=[r["i"] for r in rows if not r["uv"]]))
    cls = (transformers.Qwen3_5ForConditionalGeneration if key == "q4"
           else transformers.AutoModelForImageTextToText)
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=dtype,
        attn_implementation="sdpa", device_map={"": "cuda:0" if cuda else "cpu"}).eval().model
    print("loaded", key, device, round(time.monotonic()-start, 2), flush=True)
    logs = []
    with torch.inference_mode():
        for r in rows:
            if not r["uv"]:
                continue
            begin = time.monotonic()
            data = {k: v.to(device) for k, v in batch(pro, r).items()}
            n = len(logs)
            slots, err = extract(model, key, data, r, n == 0)
            require(slots.shape == (4, 2, 2560 if key == "q4" else 4096) and
                    np.isfinite(slots).all(), "invalid readouts")
            np.save(out/f"slot{n:02}.npy", slots, allow_pickle=False)
            logs.append(dict(i=r["i"], standard_error=err, length=data["input_ids"].shape[1],
                             cells=int(np.prod(r["grid"])), seconds=time.monotonic()-begin))
            print("pilot", n+1, "/14", logs[-1]["length"], round(logs[-1]["seconds"], 3),
                  "elapsed", round(time.monotonic()-start, 2), flush=True)
            dump(out/f"row{n:02}.json", logs[-1])
    require(len(logs) == 14 and code() == initial, "coverage or code drift")
    dump(out/"seal.json", dict(total_seconds=time.monotonic()-start, rows=len(logs),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_gpu_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
        files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "cuda"])
    parser.add_argument("key", choices=["q4", "q8"])
    for name in ("archive", "models", "inputs", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
