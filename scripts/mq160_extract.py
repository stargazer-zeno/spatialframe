"""Extract four unseen views from the MQ160 input plan on one assigned GPU.

python -B scripts/mq160_extract.py TRAIN16 PLAN PLAN_PIN MODEL_DIR NEW_OUT [--shared]
Only label-free inputs and original frozen states are used. Keep seals private.
"""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np

from mq8_data import digest, dump
from mq10_crops import REVISIONS
from mq16_features import MODES, BATCH, PIXELS, TOKENS, SEED, prompt
from mq16_fit import load, require
from mq158_fit import FIT, ORDER, MODELS
from mq160_plan import picture, transform


def version(path):
    if path.name == MODELS["q4"]:
        return load(Path("artifacts/paired_diagnostic_v2/model_manifest.json"))["resolved_revision"]
    meta = load(path/".download/final-audit.json")
    require(meta["result"] == "PASS", "model audit")
    return meta["revision"]


def similarity(old, new):
    a, b = old.astype(float), new.astype(float)
    denom = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
    require(a.shape == b.shape and (denom > 0).all(), "invalid calibration")
    cos = np.sum(a*b, axis=-1)/denom
    return dict(min_cos=float(cos.min()), median_cos=float(np.median(cos)),
                relative_l2=float(np.linalg.norm(a-b)/np.linalg.norm(a)),
                exact_vectors=int((a == b).all(-1).sum()))


def run(root, plan, plan_pin, path, out, shared):
    import torch
    import transformers
    from PIL import __version__ as pillow
    started = time.monotonic()
    out.mkdir()
    require(digest(plan) == plan_pin and digest(root/"fit/seal.json") == FIT, "input hash")
    job = load(plan)
    name = path.name
    rows = job["rows"]
    require(name in MODELS.values() and len(rows) == len(job["ids"]) == 223
            and all(set(r) == {"name", "sha", "question", "options"} for r in rows)
            and job["order"] == list(ORDER) and job["source"] == FIT, "task")
    source = root/name
    require(digest(source/"seal.json") == load(root/"fit/seal.json")["sources"][name], "archive")
    for k in ("config.json", "states.npy"):
        require(digest(source/k) == load(source/"seal.json")["files"][k], "old "+k)
    cfg = load(source/"config.json")
    rev = version(path)
    require(cfg["revision"] == rev == REVISIONS[name] and cfg["transformers"] == transformers.__version__
            and cfg["torch"] == str(torch.__version__) and cfg["pillow"] == pillow
            and cfg["pixels"] == PIXELS and cfg["batch"] == BATCH and cfg["seed"] == SEED
            and cfg["code"] == digest(Path(__file__).with_name("mq16_features.py")), "old setup")
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] > 40*1024**3, "headroom")
    torch.cuda.set_per_process_memory_fraction(.32, 0)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    cls = transformers.AutoModelForImageTextToText
    template = {}
    if name == MODELS["q4"]:
        cls = transformers.Qwen3_5ForConditionalGeneration
        template["enable_thinking"] = False
    pro = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
    pro.tokenizer.padding_side = "left"
    pro.image_processor.size["shortest_edge"] = PIXELS[0]
    pro.image_processor.size["longest_edge"] = PIXELS[1]
    require([pro.tokenizer.encode(t, add_special_tokens=False) for t in TOKENS] == cfg["ids"],
            "tokenizer")
    model = cls.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    depth = cfg["depths"][1]
    length = model.config.text_config.num_hidden_layers
    require(depth == 3*length//4 and length == cfg["depths"][-1], "depth")
    old = np.load(source/"states.npy", mmap_mode="r")
    ref = old[[MODES.index(k) for k in ORDER]][:, np.array(job["ids"][:BATCH]), 1]
    h = np.empty((4, len(rows), old.shape[-1]), dtype=np.float16)
    calibration = np.empty_like(ref)
    usage = np.zeros((2, 4, len(rows), 5), dtype=np.int32)
    timing = np.zeros((2, 4))
    slept = 0.
    print("loaded", name, depth, round(time.monotonic()-started, 2), "shared", shared, flush=True)
    with torch.inference_mode():
        for start in range(0, len(rows), BATCH):
            chunk = rows[start:start+BATCH]
            pics = [picture(r) for r in chunk]
            texts = []
            for row in chunk:
                chat = [dict(type="image"), dict(type="text", text=prompt(row, "native"))]
                texts.append(pro.apply_chat_template([dict(role="user", content=chat)],
                                                      tokenize=False, add_generation_prompt=True, **template))
            for turn in ((0, 1) if start == 0 else (1,)):
                for j, mode in enumerate(ORDER):
                    require(torch.cuda.mem_get_info()[0] > 12*1024**3, "low free memory")
                    imgs = [transform(pic, turn, mode) for pic in pics]
                    require(all(p.size == (a.size[::-1] if turn else a.size)
                                for p, a in zip(imgs, pics)), "image shape")
                    batch = pro(text=texts, images=imgs, padding=True, return_tensors="pt")
                    tick = time.monotonic()
                    x = batch.to("cuda")
                    counts = (x["input_ids"] == model.config.image_token_id).sum(1)
                    grid = x["image_grid_thw"]
                    require(x["attention_mask"][:, -1].all() and (counts > 0).all() and
                            torch.equal(counts, grid.prod(1)//pro.image_processor.merge_size**2), "tokens")
                    y = model.model(**x, use_cache=False, output_hidden_states=True)
                    require(len(y.hidden_states) == length+1, "layers")
                    state = y.hidden_states[depth][:, -1].float().half().cpu().numpy()
                    require(np.isfinite(state).all(), "nonfinite response")
                    if turn:
                        h[j, start:start+len(chunk)] = state
                    else:
                        calibration[j] = state
                    item = torch.column_stack((counts, x["attention_mask"].sum(1), grid)).cpu().numpy()
                    usage[turn, j, start:start+len(chunk)] = item
                    if j:
                        np.testing.assert_array_equal(item, usage[turn, 0, start:start+len(chunk)])
                    if start == 0 and turn:
                        np.testing.assert_array_equal(item, usage[0, j, :BATCH][:, [0, 1, 2, 4, 3]])
                    del y, x, batch
                    torch.cuda.synchronize()
                    dt = time.monotonic()-tick
                    timing[turn, j] += dt
                    if shared:
                        delay = max(.3, 3*dt)
                        time.sleep(delay)
                        slept += delay
                if not turn:
                    stats = similarity(ref, calibration)
                    np.save(out/"calibration.npy", calibration)
                    dump(out/"calibration.json", stats)
                    print("replay", stats, flush=True)
                    require(stats["min_cos"] >= .95 and stats["median_cos"] >= .99, "calibration")
            if start % (BATCH*5) == 0 or start+len(chunk) == len(rows):
                print("rotated", start+len(chunk), round(time.monotonic()-started, 2), flush=True)
    require((usage[1, :, :, 0] > 0).all(), "coverage")
    np.save(out/"turned.npy", h)
    np.save(out/"usage.npy", usage)
    names = ("turned.npy", "usage.npy", "calibration.json", "calibration.npy")
    meta = dict(model=name, revision=rev, depth=depth, seed=SEED, plan=plan_pin, order=list(ORDER),
                torch=str(torch.__version__), transformers=transformers.__version__, pillow=pillow,
                python=sys.version.split()[0], device=torch.cuda.get_device_name(0),
                pid=os.getpid(), timing=timing.tolist(), shared=shared, slept=slept,
                elapsed=time.monotonic()-started, peak_bytes=torch.cuda.max_memory_allocated(),
                code=digest(Path(__file__)), files={k: digest(out/k) for k in names})
    dump(out/"seal.json", meta)
    print("sealed", name, digest(out/"seal.json"), meta["elapsed"], meta["peak_bytes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "plan", "plan_pin", "path", "out"):
        parser.add_argument(arg, type=str if arg == "plan_pin" else Path)
    parser.add_argument("--shared", action="store_true")
    run(**vars(parser.parse_args()))
