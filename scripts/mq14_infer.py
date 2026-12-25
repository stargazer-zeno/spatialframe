"""Serial MQ14 frozen inference, one model and split per invocation.

Run mq14_infer.py DATA PLAN NEW_OUT MODEL from project root. Only read public
prompts, image references and model configuration. Keep original batches of
four and optical resolution. Save four letter scores, hashes, timing and cost.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from mq8_data import checked, digest, dump
from mq10_crops import REVISIONS
from mq13_infer import pixels

CLASSES = list("ABCD")


PER_GROUP = 184


def prepare_views(data, job):
    from PIL import Image
    refs = job["paths"]
    size = tuple(job["size"])
    mask = job["gray"]
    assert len(refs) in (1,4) and len(size)==2
    assert len(mask)==len(set(mask)) and set(mask)<=set(range(len(refs)))
    for i, ref in enumerate(refs):
        im = pixels(data, ref["path"], ref["sha"], ref["rgb"])
        assert list(im.size) == ref["size"]
        if i in mask:
            assert im.size == size
            yield Image.new("RGB",size,(128,128,128))
        elif im.size != size:
            yield im.resize(size, Image.Resampling.BICUBIC)
        else:
            yield im


def infer(data, plan, out, path, batch=4):
    import torch
    import transformers
    from PIL import __version__ as pillow

    jobs = checked(plan,"public.jsonl","public.seal.json")
    seal = json.loads((plan/"public.seal.json").read_bytes())
    assert len(jobs)==seal["n"]=={"dev":32,"hold":17}[seal["split"]]*PER_GROUP
    assert all(set(j) == {"paths","prompt","size","gray"} for j in jobs)
    assert seal["code"]==digest(Path(__file__).with_name("mq14_data.py"))
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert path.name in REVISIONS and batch==4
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
    pro.image_processor.size["longest_edge"] = 196608
    tokens = [pro.tokenizer.encode(v,add_special_tokens=False) for v in CLASSES]
    assert all(len(t)==1 for t in tokens) and len({t[0] for t in tokens})==4
    dump(out/"config.json",dict(batch=batch,split=seal["split"],revision=rev,model=path.name,
         seed=20261225,code=digest(Path(__file__)),jobs=digest(plan/"public.jsonl"),
         tokens=tokens,labels=CLASSES,torch=torch.__version__,transformers=transformers.__version__,
         device=torch.cuda.get_device_name(),python=sys.version,pillow=pillow,
         pixels=[65536,196608],dtype="bfloat16",host=os.uname().nodename,pid=os.getpid()))
    model = cls.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                               attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    weight = model.get_output_embeddings().weight[[v[0] for v in tokens]].float().detach()
    template = {"enable_thinking":False} if path.name == "Qwen3.5-4B" else {}
    visual_tokens, input_tokens = 0, 0
    per_slot = {}
    segment = time.monotonic()
    loaded = time.monotonic()
    with torch.inference_mode(), (out/"logits.jsonl").open("x") as f:
        for k in range(0, len(jobs), batch):
            part = jobs[k:k+batch]
            n = len(part[0]["paths"])
            texts, images = [], []
            for job in part:
                assert len(job["paths"]) == n
                content = []
                for im in prepare_views(data,job):
                    images.append(im)
                    content.append(dict(type="image"))
                content.append(dict(type="text",text=job["prompt"]))
                texts.append(pro.apply_chat_template([dict(role="user",content=content)],
                             tokenize=False, add_generation_prompt=True, **template))
            x = pro(text=texts, images=images or None, padding=True, return_tensors="pt").to("cuda")
            assert x["attention_mask"][:,-1].all()
            counts = (x["input_ids"] == model.config.image_token_id).sum(1)
            if n:
                grid = x["image_grid_thw"]
                assert len(grid) == n*batch
                merge = pro.image_processor.merge_size
                expected = grid.prod(1).reshape(batch, n).sum(1) // (merge*merge)
                assert torch.equal(counts, expected)
            else:
                assert not counts.any() and "pixel_values" not in x
            visual_tokens += int(counts.sum())
            input_tokens += int(x["attention_mask"].sum())
            hidden = model.model(**x, use_cache=False).last_hidden_state[:, -1].float()
            logits = hidden @ weight.T
            assert torch.isfinite(logits).all() and logits.shape == (batch,4)
            for i, scores in enumerate(logits.tolist(), start=k):
                print(json.dumps(dict(index=i, scores=scores)),file=f)
            done = k + batch
            arm = (k%PER_GROUP)//8
            record = per_slot.setdefault(arm,dict(contexts=0,image_tokens=0,input_tokens=0,seconds=0.))
            record["image_tokens"] += int(counts.sum())
            record["input_tokens"] += int(x["attention_mask"].sum())
            record["contexts"] += batch
            record["seconds"] += time.monotonic()-segment
            segment = time.monotonic()
            if done == 4*PER_GROUP:
                elapsed = time.monotonic()-loaded
                estimate = time.monotonic()-start + elapsed*(len(jobs)-done)/done
                dump(out/"throughput.json", dict(contexts=done, seconds=elapsed,
                     estimated_total_s=estimate, visual_tokens=visual_tokens))
                print("four groups, projected seconds", round(estimate,2), flush=True)
                if estimate > 1700:
                    raise RuntimeError("time projection exceeds half-hour model allocation")
            if done%PER_GROUP == 0 or done == batch:
                f.flush()
                print(done, len(jobs), round(time.monotonic()-loaded,2), flush=True)
    dump(out/"cost.json",per_slot)
    dump(out/"seal.json",dict(n=len(jobs), elapsed=time.monotonic()-start,
         input_tokens=input_tokens, visual_tokens=visual_tokens, peak=torch.cuda.max_memory_allocated(),
         files={k:digest(out/k) for k in ("config.json","logits.jsonl","throughput.json","cost.json")}))
    print("sealed",len(jobs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data","plan","output","model"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    infer(args.data, args.plan, args.output, args.model)
