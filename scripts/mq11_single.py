"""P0 single-window comparison on the frozen unmarked crops. No answer labels.

Run mq11_single.py prepare P0 PLAN, then infer P0 PLAN OUT --model PATH.
P0 is the original sample/ and crops/ parent. Run mq11_read.py after sealing.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

from mq8_data import checked, digest, dump
from mq10_crops import REVISIONS, crops, load_images, verified

FROZEN = "b1d25d834a3be4c5343e1ccb41d6bf8b092a0719073e0c36240639e5e07bed73"
PREFIX = "Which hand is in contact with the "
ENDING = " Answer only Yes or No."


def prompts(q):
    if q.startswith(PREFIX):
        assert q.endswith("?") and len(q) > len(PREFIX) + 1
        obj = q[len(PREFIX):-1]
        return {"contact": f"Is the hand near the center of this crop in contact with the {obj}?" + ENDING,
                "visible": f"Is the {obj} visible anywhere in this crop?" + ENDING}
    assert q.startswith("Which hand ") and q.endswith("?")
    return {"action": q + " Is the hand near the center of this crop the answer to this question?" + ENDING}


def build(root):
    assert digest(root/"crops/jobs.jsonl") == FROZEN
    rows, pairs = verified(root/"sample", root/"crops")
    images = load_images(rows)
    questions = {r["id"]: r["question"] for r in rows}
    jobs, pixels = [], {}
    assert len(images) == 25 and len(rows) == 40
    assert len(pairs) == 240
    for a, b in zip(pairs[::2], pairs[1::2]):
        assert a["order"] == 0 and b["order"] == 1
        assert a["hashes"] == b["hashes"][::-1]
        for side, im in enumerate(crops(a, images)):
            h = sha256(im.tobytes()).hexdigest()
            assert h == a["hashes"][side]
            pixels[h] = im
            for kind, text in prompts(questions[a["id"]]).items():
                jobs.append(dict(id=a["id"], condition=a["condition"], side=side,
                                 kind=kind, pixel=h, text=text))
    assert len(jobs) == 420
    return jobs, pixels


def prepare(root, plan):
    jobs, pixels = build(root)
    plan.mkdir()
    with (plan/"jobs.jsonl").open("x") as f:
        for j in jobs:
            print(json.dumps(j, sort_keys=True), file=f)
    dump(plan/"seal.json", dict(n=len(jobs), code=digest(Path(__file__)), pairs=FROZEN,
                                files={"jobs.jsonl":digest(plan/"jobs.jsonl")}))
    print("sealed", len(jobs), "single inputs,", len(pixels), "unique crops")


def verified_plan(root, plan):
    jobs, pixels = build(root)
    seal = json.loads((plan/"seal.json").read_bytes())
    assert seal["pairs"] == FROZEN and seal["n"] == len(jobs)
    assert seal["code"] == digest(Path(__file__))
    assert jobs == checked(plan, "jobs.jsonl", "seal.json")
    return jobs, pixels


def infer(root, plan, out, path, batch):
    import torch
    import transformers
    from PIL import __version__ as pillow

    jobs, pixels = verified_plan(root, plan)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert path.name in REVISIONS and batch>0
    start = time.monotonic()
    out.mkdir()
    torch.set_num_threads(2)
    torch.manual_seed(20261225)
    cls = transformers.AutoModelForImageTextToText
    if path.name=="Qwen3.5-4B":
        cls = transformers.Qwen3_5ForConditionalGeneration
        rev = json.loads(Path("artifacts/paired_diagnostic_v2/model_manifest.json").read_bytes())["resolved_revision"]
    else:
        meta = json.loads((path/".download/final-audit.json").read_bytes())
        assert meta["result"]=="PASS"
        rev = meta["revision"]
    assert rev==REVISIONS[path.name]
    pro = transformers.AutoProcessor.from_pretrained(path,local_files_only=True)
    pro.tokenizer.padding_side = "left"
    pro.image_processor.size["shortest_edge"] = 65536
    pro.image_processor.size["longest_edge"] = 131072
    tokens = [pro.tokenizer.encode(v,add_special_tokens=False) for v in ("Yes", "No")]
    assert all(len(t)==1 for t in tokens) and tokens[0]!=tokens[1]
    dump(out/"config.json",dict(batch=batch,revision=rev,model=path.name,
         seed=20261225,code=digest(Path(__file__)),jobs=digest(plan/"jobs.jsonl"),
         tokens=tokens,labels=["Yes","No"],torch=torch.__version__,transformers=transformers.__version__,
         device=torch.cuda.get_device_name(),python=sys.version,pillow=pillow,
         pixels=[65536,131072],dtype="bfloat16",host=os.uname().nodename,pid=os.getpid()))
    model = cls.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                               attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    weight = model.get_output_embeddings().weight[[v[0] for v in tokens]].float().detach()
    # Keep identifiers, source, neighboring crops and the other question out of each context.
    template = {"enable_thinking":False} if path.name == "Qwen3.5-4B" else {}
    visual_tokens = 0
    with torch.inference_mode(), (out/"logits.jsonl").open("x") as f:
        for k in range(0, len(jobs), batch):
            part = jobs[k:k+batch]
            images = [pixels[j["pixel"]] for j in part]
            texts = []
            for j in part:
                content = [dict(type="image"), dict(type="text", text=j["text"])]
                texts.append(pro.apply_chat_template([dict(role="user", content=content)],
                             tokenize=False, add_generation_prompt=True, **template))
            data = pro(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
            assert len(data["image_grid_thw"]) == len(part) and data["attention_mask"][:, -1].all()
            visual_tokens += int((data["input_ids"] == model.config.image_token_id).sum())
            hidden = model.model(**data, use_cache=False).last_hidden_state[:, -1].float()
            ab = hidden @ weight.T
            assert torch.isfinite(ab).all() and len(ab) == len(part)
            for i, yn in enumerate(ab.tolist(), start=k):
                print(json.dumps(dict(index=i, yn=yn)), file=f)
            if k % (batch * 10) == 0:
                print(k + len(part), len(jobs), flush=True)
    assert visual_tokens > 0
    dump(out/"seal.json", dict(n=len(jobs), elapsed=time.monotonic()-start,
         visual_tokens=visual_tokens, peak=torch.cuda.max_memory_allocated(),
         files={k:digest(out/k) for k in ("config.json","logits.jsonl")}))
    print("sealed", len(jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "infer"])
    parser.add_argument("root", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.plan)
    else:
        if not args.model or not args.out:
            parser.error("infer needs OUT and --model PATH")
        infer(args.root, args.plan, args.out, args.model, args.batch)
