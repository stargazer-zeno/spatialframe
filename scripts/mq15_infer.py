"""Score frozen MQ15 prompt variants, reading only the public input plan.

From project root run mq15_infer.py TASK IMAGE_ROOT PLAN NEW_OUT MODEL.
Use the MindCube data root for around and PLAN itself for video. One GPU,
one split, one model. Preserve letter logits, time, token counts and digests.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from mq8_data import checked, digest, dump
from mq10_crops import REVISIONS
from mq15_inputs import ARMS, sample

CLASSES = list("ABCD")
N = {"around":{"dev":144, "hold":72}, "video":{"dev":64,"hold":192}}
LIMITS = {"around":(65536,196608), "video":(32768,98304)}


def inputs(task, plan):
    rows = checked(plan,"public.jsonl","public.seal.json")
    seal = json.loads((plan/"public.seal.json").read_bytes())
    assert len(rows)==seal["n"]==N[task][seal["split"]]
    keys = {"question","options","frames","donor","query" if task=="around" else "indices"}
    assert all(set(r)==keys for r in rows)
    assert seal["seed"]==20261226
    assert seal["code"]==digest(Path(__file__).with_name(f"mq15_{task}.py"))
    return rows,seal


def budget_ok(wall, sleeping):
    """Cap projected non-sleep time at one hour and wall time at two hours."""
    return 0 <= sleeping < wall <= 7200 and wall - sleeping <= 3600


def infer(task, data, plan, out, path, batch=4):
    import torch
    import transformers
    from PIL import __version__ as pillow
    jobs,seal = inputs(task,plan)
    modes = ARMS[task]
    total = len(jobs)*len(modes)
    low,high = LIMITS[task]
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert path.name in REVISIONS and batch==4
    # Explicit opt-in for a shared GPU. No changes to examples, logits or batch size.
    throttle = float(os.getenv("MQ15_REST_RATIO","0"))
    memory_fraction = float(os.getenv("MQ15_MEMORY_FRACTION","1"))
    assert 0 <= throttle <= 10 and 0 < memory_fraction <= 1
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    rest = 0.
    start = time.monotonic()
    out.mkdir()
    torch.set_num_threads(2)
    torch.manual_seed(20261226)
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
    pro.image_processor.size["shortest_edge"] = low
    pro.image_processor.size["longest_edge"] = high
    tokens = [pro.tokenizer.encode(v,add_special_tokens=False) for v in CLASSES]
    assert all(len(t)==1 for t in tokens) and len({t[0] for t in tokens})==4
    dump(out/"config.json",dict(batch=batch,throttle=throttle,memory_fraction=memory_fraction,split=seal["split"],revision=rev,model=path.name,
         seed=20261226,code=digest(Path(__file__)),jobs=digest(plan/"public.jsonl"),
         tokens=tokens,labels=CLASSES,torch=torch.__version__,transformers=transformers.__version__,
         device=torch.cuda.get_device_name(),python=sys.version,pillow=pillow,
         pixels=[low,high],task=task,arms=modes,renderer=digest(Path(__file__).with_name("mq15_inputs.py")),dtype="bfloat16",host=os.uname().nodename,pid=os.getpid()))
    model = cls.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                               attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    weight = model.get_output_embeddings().weight[[v[0] for v in tokens]].float().detach()
    template = {"enable_thinking":False} if path.name == "Qwen3.5-4B" else {}
    visual_tokens, input_tokens = 0, 0
    costs = {m:dict(n=0,input_tokens=0,visual_tokens=0,seconds=0.) for m in modes}
    loaded = time.monotonic()
    with torch.inference_mode(), (out/"logits.jsonl").open("x") as f:
        for k in range(0,len(jobs),batch):
            for mode in modes:
                tick = time.monotonic()
                images,texts = [],[]
                n = None
                for i in range(k,k+batch):
                    pics,prompt = sample(task,data,jobs,i,mode)
                    if n is not None:
                        assert n==len(pics)
                    n = len(pics)
                    images.extend(pics)
                    content = [dict(type="image") for _ in pics]+[dict(type="text",text=prompt)]
                    texts.append(pro.apply_chat_template([dict(role="user",content=content)],
                                 tokenize=False,add_generation_prompt=True,**template))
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
                if throttle:
                    torch.cuda.synchronize()
                    forward_start = time.monotonic()
                hidden = model.model(**x, use_cache=False).last_hidden_state[:, -1].float()
                logits = hidden @ weight.T
                assert torch.isfinite(logits).all() and logits.shape == (batch,4)
                for i, scores in enumerate(logits.tolist(), start=k):
                    print(json.dumps(dict(index=i,mode=mode,scores=scores)),file=f)
                rec = costs[mode]
                rec["seconds"] += time.monotonic()-tick
                rec["n"] += batch
                rec["input_tokens"] += int(x["attention_mask"].sum())
                rec["visual_tokens"] += int(counts.sum())
                del x, hidden
                if throttle:
                    end = time.monotonic()
                    time.sleep(throttle * (end-forward_start))
                    rest += time.monotonic()-end
                    if torch.cuda.mem_get_info()[0] < 10 * 1024**3:
                        raise RuntimeError("Low shared GPU headroom, ending this run")
                if not budget_ok(time.monotonic()-start, rest):
                    raise RuntimeError("Exceeded the active or wall budget")
            f.flush()
            done = (k+batch)*len(modes)
            elapsed = time.monotonic()-loaded
            if k==0:
                estimate = time.monotonic()-start+elapsed*(total-done)/done
                pause = rest*total/done
                dump(out/"throughput.json",dict(contexts=done,seconds=elapsed,estimated_rest_s=pause,
                     estimated_total_s=estimate,visual_tokens=visual_tokens))
                print("first batch projected seconds",round(estimate,1),flush=True)
                if not budget_ok(estimate, pause):
                    raise RuntimeError("First batch exceeds the active or wall budget")
            print(done,total,round(elapsed,1),flush=True)
    assert sum(x["n"] for x in costs.values())==total
    dump(out/"cost.json",costs)
    dump(out/"seal.json",dict(n=total,rest=rest,elapsed=time.monotonic()-start,
         input_tokens=input_tokens,visual_tokens=visual_tokens,peak=torch.cuda.max_memory_allocated(),
         files={k:digest(out/k) for k in ("config.json","logits.jsonl","throughput.json","cost.json")}))
    print("sealed",total)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=ARMS)
    for field in ("data","plan","output","model"):
        p.add_argument(field,type=Path)
    a = p.parse_args()
    infer(a.task,a.data,a.plan,a.output,a.model)
