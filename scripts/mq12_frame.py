"""Score one marked target in two reference frames. No side annotations are read.

From root: mq12_frame.py prepare MQ9 P0 PLAN, then infer MQ9 P0 PLAN OUTPUT
--model PATH. Reuse only the final anonymous locations and verify rendered RGB.
"""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import time

from mq8_data import checked, digest, dump
from mq8_vlm import tag
from mq10_crops import REVISIONS

CLASSES = ["Left", "left", "Right", "right"]
PROMPTS = {
    "image": "In the image, is the red ring to the left or right of the blue ring?",
    "body": "Is the hand marked by the red ring the person's left hand or right hand?",
}
SUFFIX = " Answer with only Left or Right."


def inputs(views, p0):
    items = {}
    for group, n in (("pilot", 304), ("fixed", 76)):
        path = views/group
        rows = checked(path, "public.jsonl", "inputs.seal.json")
        pos = checked(path, "regions.jsonl", "pose.seal.json")
        assert len(rows) == len(pos) == n
        for r, p in zip(rows, pos):
            assert r["id"] == p["id"] and set(p) == {"id","points"}
            items[r["id"]] = dict(r, points=p["points"], group=group)
    q = checked(p0/"sample", "public.jsonl", "seal.json")
    counts = Counter(r["sha"] for r in q)
    for r in q:
        if counts[r["sha"]] == 1:
            items[r["id"]] = dict(r, group="mirror")
    assert len(items) == len({r["sha"] for r in items.values()}) == 390
    for r in items.values():
        p = r["points"]
        assert len(p) == 2 and p[0][0] < p[1][0]
    return items


def render(items):
    from PIL import Image
    for key, r in items.items():
        raw = Path(r["image"]).read_bytes()
        assert sha256(raw).hexdigest() == r["sha"]
        with Image.open(io.BytesIO(raw)) as f:
            photo = f.convert("RGB")
        for bg in (["photo"] if r["group"] == "pilot" else ["photo", "gray"]):
            base = photo if bg == "photo" else Image.new("RGB", photo.size, (128,128,128))
            for target in (0, 1):
                im = tag(base, r["points"], target)
                pixel = sha256(im.tobytes()).hexdigest()
                for frame, question in PROMPTS.items():
                    yield dict(id=key, bg=bg, target=target, frame=frame, pixel=pixel,
                               prompt=question+SUFFIX), im


def prepare(views, p0, plan):
    from PIL import __version__ as pillow
    items = inputs(views, p0)
    plan.mkdir()
    count = 0
    with (plan/"jobs.jsonl").open("x") as f:
        for job, _ in render(items):
            print(json.dumps(job, sort_keys=True), file=f)
            count += 1
    assert count == 1904
    dump(plan/"seal.json", dict(n=count, code=digest(Path(__file__)), pillow=pillow,
         files={"jobs.jsonl":digest(plan/"jobs.jsonl")}))
    print("sealed", len(items), "images", count, "contexts", pillow)


def infer(views, p0, plan, out, path, batch):
    import torch
    import transformers
    from PIL import __version__ as pillow

    jobs = checked(plan, "jobs.jsonl", "seal.json")
    seal = json.loads((plan/"seal.json").read_bytes())
    assert seal["code"] == digest(Path(__file__)) and seal["n"] == len(jobs) == 1904
    stream = render(inputs(views, p0))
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
    pro.image_processor.size["longest_edge"] = 524288
    tokens = [pro.tokenizer.encode(v,add_special_tokens=False) for v in CLASSES]
    assert all(len(t)==1 for t in tokens) and len({t[0] for t in tokens})==4
    dump(out/"config.json",dict(batch=batch,revision=rev,model=path.name,
         seed=20261225,code=digest(Path(__file__)),jobs=digest(plan/"jobs.jsonl"),
         tokens=tokens,labels=CLASSES,torch=torch.__version__,transformers=transformers.__version__,
         device=torch.cuda.get_device_name(),python=sys.version,pillow=pillow,
         pixels=[65536,524288],dtype="bfloat16",host=os.uname().nodename,pid=os.getpid()))
    model = cls.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                               attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    weight = model.get_output_embeddings().weight[[v[0] for v in tokens]].float().detach()
    template = {"enable_thinking":False} if path.name == "Qwen3.5-4B" else {}
    visual_tokens = 0
    with torch.inference_mode(), (out/"logits.jsonl").open("x") as f:
        for k in range(0, len(jobs), batch):
            part = jobs[k:k+batch]
            texts, images = [], []
            for job in part:
                expected, im = next(stream)
                assert expected == job
                images.append(im)
                content = [dict(type="image"), dict(type="text", text=job["prompt"])]
                texts.append(pro.apply_chat_template([dict(role="user", content=content)],
                             tokenize=False, add_generation_prompt=True, **template))
            data = pro(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
            assert len(data["image_grid_thw"]) == len(part) and data["attention_mask"][:, -1].all()
            visual_tokens += int((data["input_ids"] == model.config.image_token_id).sum())
            hidden = model.model(**data, use_cache=False).last_hidden_state[:, -1].float()
            scores = hidden @ weight.T
            assert torch.isfinite(scores).all() and scores.shape == (len(part), 4)
            for i, vals in enumerate(scores.tolist(), start=k):
                print(json.dumps(dict(index=i, scores=vals)), file=f)
            if k % (batch * 25) == 0:
                print(k + len(part), len(jobs), flush=True)
    assert visual_tokens > 0 and next(stream, None) is None
    dump(out/"seal.json", dict(n=len(jobs), elapsed=time.monotonic()-start,
         visual_tokens=visual_tokens, peak=torch.cuda.max_memory_allocated(),
         files={k:digest(out/k) for k in ("config.json","logits.jsonl")}))
    print("sealed", len(jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "infer"])
    for field in ("views", "p0", "plan"):
        parser.add_argument(field, type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--batch", type=int, default=4)
    a = parser.parse_args()
    if a.mode == "prepare":
        prepare(a.views, a.p0, a.plan)
    else:
        if not a.model or not a.out:
            parser.error("infer needs OUT and --model PATH")
        infer(a.views, a.p0, a.plan, a.out, a.model, a.batch)
