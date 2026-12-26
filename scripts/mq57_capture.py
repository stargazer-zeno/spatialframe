"""Frozen MQ57 responses, with a mandatory four-image preflight and repeat.

python -B scripts/mq57_capture.py q4|q8 BLIND MQ8 MODELS NEW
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
from mq8_vlm import tag
from mq16_fit import require, load
from mq23_transfer import verify
from mq34_vlm import processor, settings
from mq53_vision import guard, MIB, RESERVE, CAP, WIDTH
from mq57_prepare import views, photo

ARMS = ("direct", "identity", "action", "boxed")
SUFFIX = "\nIdentify the hand by the color of the ring on it. Respond with a single color word."


def code():
    base = Path(__file__).parent
    return {p: digest(base/p) for p in (
        "mq57_capture.py", "mq57_prepare.py", "mq8_vlm.py", "mq34_vlm.py", "mq34_views.py",
        "mq53_vision.py", "../reports/mq57_factor/protocol.md", "../reports/mq57_factor/frame.md")}


def requests(im, person, points, name, obj):
    from PIL import ImageDraw
    def mark(image, box, color):
        out = image.copy()
        x, y, u, v = box
        ImageDraw.Draw(out).rectangle((x, y, min(u, im.width-1), min(v, im.height-1)),
                                      outline=color, width=max(1, round(min(im.size)*.005)))
        return out
    actor = mark(im, person, "#c0c0c0")
    boxed = mark(actor, obj, "#00d861")
    ask = "Which hand of the person in the gray box is holding the " + name.replace("_", " ") + "?"
    who = "Which marked hand is the anatomical left hand of the person in the gray box?"
    for arm in ARMS:
        for j in range(2):
            if arm == "direct":
                options = ("A. Right\nB. Left" if j else "A. Left\nB. Right")
                yield actor, ask+"\n"+options+"\nAnswer with the option letter only."
            else:
                yield tag(boxed if arm == "boxed" else actor, points, j), (who if arm == "identity" else ask)+SUFFIX


def inputs(r):
    items = list(requests(photo(r), r["person"], r["points"], r["name"], r["obj"]))
    stamps = [[sha256(im.tobytes()).hexdigest(), sha256(t.encode()).hexdigest()] for im, t in items]
    require(len(set(s[0] for s in stamps)) == 5 and len(set(s[1] for s in stamps)) == 4,
            "rendering or prompt")
    return items, stamps


def batch(pro, items):
    texts, images = [], []
    for im, prompt in items:
        chat = [dict(role="user", content=[dict(type="image"), dict(type="text", text=prompt)])]
        texts.append(pro.apply_chat_template(chat, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False))
        images.append(im)
    return pro(text=texts, images=images, padding=True, return_tensors="pt")


def check(row, i, stamps):
    a = np.array(row["scores"])
    n = np.asarray(row["tokens"])
    require(row["i"] == i and row["stamp"] == stamps and a.shape == (8, 10) and
            n.shape == (8,) and min(n) > 0 and len(set(n[2:4])) == len(set(n[4:])) == 1 and
            np.isfinite(a).all() and row["free"] >= RESERVE, "response integrity")
    return a


def replay(folder, blind, archive, key):
    seal = load(folder/"seal.json")
    require(set(seal["files"]) == {"states.npy", "projection.npy", "config.json", "scores.jsonl",
                                   "pilot.jsonl"}, "archive")
    verify(folder, seal["files"])
    cfg = settings(archive, key)
    rec = load(folder/"config.json")
    require(rec["code"] == code() and rec["source"] == digest(blind/"seal.json")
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
    dump(out/"config.json", dict(key=key, arms=list(ARMS), source=digest(blind/"seal.json"),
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
                                      shape=(len(rows), 8, WIDTH[key]))
    print("ready", key, guard(torch, RESERVE), flush=True)
    pilots = []
    with torch.inference_mode():
        for file, count in (("pilot.jsonl", 4), ("scores.jsonl", len(rows))):
            with (out/file).open("x") as f:
                for i, r in enumerate(rows[:count]):
                    items, stamps = inputs(r)
                    row = dict(i=i, stamp=stamps, free=guard(torch, RESERVE), scores=[], tokens=[], seconds=0.)
                    for j in (0, 4):
                        pack = batch(pro, items[j:j+4])
                        ids = pack["input_ids"]
                        require(pack["attention_mask"][:, -1].all() and
                                torch.equal(ids[2], ids[3]) and (j == 0 or torch.equal(
                                    ids, ids[:1].expand_as(ids))), "prompt drift")
                        row["tokens"].extend(pack["attention_mask"].sum(1).tolist())
                        now = time.monotonic()
                        h = model.model(**pack.to("cuda"), use_cache=False).last_hidden_state[:, -1].float()
                        row["scores"].extend((h @ params.T).cpu().tolist())
                        if file == "scores.jsonl":
                            table[i, j:j+4] = h.cpu().numpy()
                        del h, pack
                        torch.cuda.synchronize()
                        row["seconds"] += time.monotonic()-now
                        row["free"] = min(row["free"], guard(torch, RESERVE))
                    s = check(row, i, stamps)
                    if file == "pilot.jsonl":
                        pilots.append(s)
                    elif i < 4:
                        np.testing.assert_array_equal(s, pilots[i])
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    if i+1 in (4, 40, 80, 112):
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
