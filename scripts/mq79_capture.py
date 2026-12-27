"""Blind one-card MQ79 image probes. No MirrorQA questions, labels or pose inputs.

python -B scripts/mq79_capture.py MQ8 MODELS IMAGES_JSON NEW [--share]
Run with a single visible GPU UUID. Write two-view scores and raw inverse maps.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from mq8_data import digest, dump
from mq33_inputs import image
from mq34_vlm import processor, settings
from mq57_capture import batch
from mq73_capture import MIB, REV, guard
from mq77_inputs import load
from mq77_policy import require

PIN = "7c0412978125791b0700665bd868e051f482841d74218d2c8c09dbc7f831d481"
DEPTH = "5426e4f0f36572d16453bbda7a8389317b1bef99"
FILES = {"config.json": "c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75",
         "model.safetensors": "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
         "preprocessor_config.json": "d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84"}
SEED, CAP, FLOOR = 20261227, 14336, 16384
QUESTIONS = (
    "Toward which side of this image is the front of the main person's torso facing?",
    "Toward which side of this image is the main person traveling? "
    "If riding equipment, use its direction of travel.")
OPTIONS = ("A. Image left\nB. Image right", "A. Image right\nB. Image left")
PROMPTS = [q+"\n"+o+"\nAnswer with the option letter only." for q in QUESTIONS for o in OPTIONS]


def execute(archive, models, images, out, share=False):
    import torch
    import transformers
    from PIL import Image
    start = time.monotonic()
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(uuid.startswith("GPU-") and "," not in uuid and torch.cuda.device_count() == 1
            and torch.cuda.is_bf16_supported(), "single BF16 GPU")
    def clean(value):
        return str(value).lower().removeprefix("gpu-").replace("-", "")
    require(clean(torch.cuda.get_device_properties(0).uuid) == clean(uuid), "GPU binding")
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    free = guard(torch, CAP+FLOOR)
    torch.cuda.set_per_process_memory_fraction(CAP*MIB/torch.cuda.mem_get_info()[1], 0)
    rows = load(images, PIN)
    require(len(rows) == 91 and all(set(r) == {"name", "size", "sha"} for r in rows), "input")
    cfg = settings(archive, "q4")
    require(cfg["revision"] == REV and cfg["ids"][:2] == [32, 33] and
            cfg["attention"] == "sdpa", "historical config")
    droot = models/"Depth-Anything-V2-Small-hf"/"versions"/DEPTH
    for f, sha in FILES.items():
        require(digest(droot/f) == sha, "depth revision")
    out.mkdir()
    (out/"maps").mkdir()
    code = digest(Path(__file__))
    meta = dict(model=cfg["model"], revision=REV, torch=torch.__version__,
                transformers=transformers.__version__, cuda=torch.version.cuda, images=PIN,
                depth=DEPTH, seed=SEED, prompts=PROMPTS, host=os.uname().nodename, pid=os.getpid(),
                device=uuid, free_mib=free, cap_mib=CAP, reserve_mib=FLOOR, share=share,
                pixels=cfg["pixels"], code=code, attention="sdpa", ids=[32, 33])
    dump(out/"config.json", meta)
    print("launch", meta["pid"], meta["host"], free, "shared", share, flush=True)
    pro = processor(models, cfg)
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    head = model.get_output_embeddings().weight[[32, 33]].float().detach()
    dep = transformers.AutoModelForDepthEstimation.from_pretrained(
        droot, local_files_only=True, dtype=torch.float32).eval().to("cuda")
    proc = transformers.AutoImageProcessor.from_pretrained(droot, local_files_only=True)
    print("ready", guard(torch, FLOOR), flush=True)

    def once(i):
        im = image(rows[i])
        views = [im, im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
        z, tokens, seconds = [], [], 0.
        for v in views:
            guard(torch, FLOOR)
            pack = batch(pro, [(v, t) for t in PROMPTS])
            tokens.append(pack["attention_mask"].sum(1).tolist())
            require(pack["attention_mask"][:, -1].all(), "left padding")
            now = time.monotonic()
            h = model.model(**pack.to("cuda"), use_cache=False).last_hidden_state[:, -1].float()
            z.append((h @ head.T).cpu().tolist())
            del h, pack
            torch.cuda.synchronize()
            dt = time.monotonic()-now
            seconds += dt
            if share:
                time.sleep(max(.1, 9*dt))
        raw = proc(images=views, return_tensors="pt")
        now = time.monotonic()
        depth = dep(**raw.to("cuda")).predicted_depth
        depth = torch.nn.functional.interpolate(depth[:, None].float(), size=im.size[::-1],
                mode="bicubic", align_corners=False)[:, 0].cpu().numpy()
        dt = time.monotonic()-now
        seconds += dt
        if share:
            time.sleep(max(.1, 9*dt))
        require(depth.shape == (2, im.height, im.width) and np.isfinite(depth).all()
                and np.isfinite(z).all() and np.shape(z) == (2, 4, 2)
                and tokens[0] == tokens[1], "capture")
        return dict(i=i, sha=rows[i]["sha"], logits=z, tokens=tokens,
                    seconds=seconds, free=guard(torch, FLOOR)), depth

    pilot = []
    with torch.inference_mode():
        for tag, n in (("pilot", 4), ("scores", len(rows))):
            with (out/(tag+".jsonl")).open("x") as fp:
                for i in range(n):
                    row, maps = once(i)
                    if tag == "pilot":
                        pilot.append((row, maps))
                    else:
                        if i < len(pilot):
                            one, other = pilot[i]
                            np.testing.assert_array_equal(row["logits"], one["logits"])
                            np.testing.assert_allclose(maps, other, rtol=1e-5, atol=1e-5)
                        np.save(out/"maps"/f"{i}.npy", maps, allow_pickle=False)
                    print(json.dumps(row, allow_nan=False), file=fp, flush=True)
                    if i+1 in (4, 20, 40, 60, 80, 91):
                        print(tag, i+1, "free", row["free"], "elapsed",
                              round(time.monotonic()-start, 1), flush=True)
    require(code == digest(Path(__file__)), "changed code")
    dump(out/"seal.json", dict(code=code, count=len(rows), seconds=time.monotonic()-start,
         peak_mib=torch.cuda.max_memory_allocated()/MIB,
         files={str(p.relative_to(out)): digest(p) for p in out.rglob("*") if p.is_file()}))
    print("complete", digest(out/"seal.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "models", "images", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--share", action="store_true")
    execute(**vars(cli.parse_args()))
