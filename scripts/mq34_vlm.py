"""MQ34 single-GPU blind logits for a sealed MQ33 capture.

mq34_vlm.py smoke|full q4|q8 MQ16 MQ8 FIRST SECOND CAPTURE MODELS NEW
Only original or anonymous ring images and their single prompts go into the model.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from mq8_data import digest, dump
from mq16_fit import require
from mq23_transfer import verify
from mq30_data import plan
from mq33_inputs import image
from mq34_views import lower, render, fingerprint, settings, MODELS, CLASSES


def processor(models, cfg):
    import torch
    import transformers
    path = models/cfg["model"]
    verify(path, cfg["metadata"])
    require((sys.version, torch.__version__, transformers.__version__, torch.version.cuda) ==
            tuple(cfg[k] for k in ("python", "torch", "transformers", "cuda")), "runtime changed")
    pro = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
    pro.tokenizer.padding_side = "left"
    for k, v in zip(("shortest_edge", "longest_edge"), cfg["pixels"]):
        pro.image_processor.size[k] = v
    ids = [pro.tokenizer.encode(t, add_special_tokens=False) for t in CLASSES]
    require(ids == [[i] for i in cfg["ids"]] and len(set(cfg["ids"])) == 10, "label tokens")
    return pro


def batch(pro, chunk):
    texts, images = [], []
    for _, im, spec in chunk:
        message = [dict(role="user", content=[dict(type="image"), dict(type="text", text=spec[1])])]
        texts.append(pro.apply_chat_template(message, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False))
        images.append(render(image(im), spec))
    data = pro(text=texts, images=images, padding=True, return_tensors="pt")
    require(data["attention_mask"][:, -1].all() and len(data["image_grid_thw"]) == len(chunk),
            "padding or image count")
    return data


def binding(key, archive, capture, mode):
    cfg = settings(archive, key)
    here = Path(__file__).parent
    return dict(key=key, mode=mode, capture=digest(capture/"seal.json"),
                historical=digest(archive/key/"config.json"),
                code={p: digest(here/(p+".py")) for p in ("mq8_vlm", "mq16_features", "mq31_chains",
                      "mq34_views", "mq34_vlm")}, protocol=digest(here.parent/"reports/mq34_joint/protocol.md"),
                **{k: cfg[k] for k in ("model", "revision", "ids", "seed", "pixels", "attention",
                                        "dtype", "batch", "thinking", "python", "torch", "transformers")})


def run(mode, key, base, archive, first, second, capture, models, out):
    import torch
    import transformers
    start = time.monotonic()
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.device_count() == 1
            and torch.cuda.is_bf16_supported(), "select one allocated GPU")
    public, idx, _, _ = plan(base)
    actual, jobs = lower(first, second, capture, public, idx)
    require(mode == actual and len(jobs) == (20 if mode == "smoke" else 369), "capture mismatch")
    cfg = settings(archive, key)
    require(cfg["attention"] == "sdpa" and cfg["dtype"] == "bfloat16", "precision")
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    pro = processor(models, cfg)
    requests = [(i, im, s) for i, im, specs, _ in jobs for s in specs]
    out.mkdir()
    dump(out/"config.json", dict(binding=binding(key, archive, capture, mode), pid=os.getpid(),
                                  device=torch.cuda.get_device_name(), host=os.uname().nodename))
    cls = (transformers.Qwen3_5ForConditionalGeneration if key == "q4"
           else transformers.AutoModelForImageTextToText)
    model = cls.from_pretrained(models/cfg["model"], local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    params = model.get_output_embeddings().weight[cfg["ids"]].float().detach()
    first_pass = time.monotonic()
    with torch.inference_mode(), (out/"logits.jsonl").open("x") as f:
        for offset in range(0, len(requests), 4):
            chunk = requests[offset:offset+4]
            data = batch(pro, chunk).to("cuda")
            hidden = model.model(**data, use_cache=False).last_hidden_state[:, -1].float()
            scores = hidden @ params.T
            require(scores.shape == (len(chunk), 10) and torch.isfinite(scores).all(), "bad output")
            for (i, _, spec), v in zip(chunk, scores.cpu().tolist()):
                print(json.dumps(dict(**fingerprint(i, spec), scores=v)), file=f)
            if offset % 100 == 0:
                f.flush()
                print(offset+len(chunk), len(requests), time.monotonic()-first_pass, flush=True)
    seal = dict(n=len(jobs), inputs=len(requests), inference_seconds=time.monotonic()-first_pass,
                total_seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                files={p: digest(out/p) for p in ("config.json", "logits.jsonl")})
    dump(out/"seal.json", seal)
    print(seal, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["smoke", "full"])
    cli.add_argument("key", choices=MODELS)
    for k in ("base", "archive", "first", "second", "capture", "models", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
