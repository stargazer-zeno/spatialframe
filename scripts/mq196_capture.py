"""Score two menu orders for each frozen question without images or task answers.

python -B scripts/mq196_capture.py BANK MODELS QUESTIONS PIN DEST [--shared]
Use the local Qwen weights and return private logits plus aggregate costs.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

from mq8_data import dump, digest
from mq16_fit import require, load
from mq23_transfer import verify
from mq73_capture import CAP, MIB, RESERVE, REV, guard
from mq176_capture import assigned_busy
from mq193_fit import seal, sources
from mq196_views import prompts, code as protocol, SEED

BANK = "3c8b9b3bc383f3febe5bc5a0fe46faae74dcab2721afc2a4f42b4569ef64e2f4"


def code():
    return protocol()+[BANK]+sources("73_capture","176_capture","196_capture")


def template(tokenizer,text):
    return tokenizer.apply_chat_template([dict(role="user",content=text)],tokenize=False,
                                         add_generation_prompt=True,enable_thinking=False)


def run(archive,models,questions,pin,dest,shared=False):
    version = code()
    import torch
    import transformers
    start = time.monotonic()
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(uuid.startswith("GPU-") and "," not in uuid and torch.cuda.device_count() == 1
            and torch.cuda.is_bf16_supported(), "single BF16 card required")
    clean = lambda s: str(s).lower().removeprefix("gpu-").replace("-", "")
    require(clean(torch.cuda.get_device_properties(0).uuid) == clean(uuid), "GPU binding")
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    mem = guard(torch, CAP+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP*MIB/torch.cuda.mem_get_info()[1], 0)
    require(digest(archive/"q4/config.json")==BANK,"model metadata")
    cfg = load(archive/"q4/config.json")
    require(cfg["revision"] == REV and cfg["model"] == "Qwen3.5-4B" and
            (sys.version, torch.__version__, transformers.__version__, torch.version.cuda) ==
            tuple(cfg[k] for k in ("python", "torch", "transformers", "cuda")), "config mismatch")
    root = models/cfg["model"]
    verify(root, cfg["metadata"])
    require(digest(questions)==pin,"questions")
    inputs = load(questions)
    require(0<len(inputs)<=85 and len(set(inputs))==len(inputs),"ordered questions")
    pro = transformers.AutoTokenizer.from_pretrained(root,local_files_only=True)
    pro.padding_side = "left"
    ids = [pro.encode(k,add_special_tokens=False) for k in "ABCD"]
    require(ids==[[32],[33],[34],[35]],"decision tokens")
    dest.mkdir()
    dump(dest/"config.json",dict(device=uuid,revision=REV,pid=os.getpid(),host=os.uname().nodename,
         model=cfg["model"],free_mib=mem,cap_mib=CAP,reserve_mib=RESERVE,seed=SEED,
         dtype="bfloat16",attention="sdpa",thinking=False,ids=ids,shared=shared,
         runtime={k:cfg[k] for k in ("python","torch","transformers","cuda")}))
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        root,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa",
        device_map={"":"cuda:0"}).eval()
    projection = model.get_output_embeddings().weight[32:36].float().detach()
    ready = time.monotonic()
    print("ready",os.getpid(),guard(torch),flush=True)

    def forward(texts):
        batch = pro([template(pro,t) for t in texts],padding=True,add_special_tokens=False,
                    return_tensors="pt")
        n = batch.attention_mask.sum(1).tolist()
        require(0<min(n) and max(n)<512 and batch.attention_mask.all().item(),"length or padding")
        x = {k:batch[k].to("cuda") for k in ("input_ids","attention_mask")}
        guard(torch)
        torch.cuda.synchronize()
        tick = time.monotonic()
        hidden = model.model(**x,use_cache=False).last_hidden_state[:,-1].float()
        logits = (hidden@projection.T).cpu().numpy()
        elapsed = time.monotonic()-tick
        require(logits.shape==(len(n),4) and np.isfinite(logits).all(),"logits")
        if shared:
            time.sleep(max(.15,4*elapsed))
        return logits,n,elapsed,guard(torch)

    with torch.inference_mode():
        pilots = []
        for i,text in enumerate(("Which foot leads as a runner steps forward?",
                                 "Which leg is nearest the viewer?")):
            for k in (2,4):
                pair = prompts(text,k)
                a = forward(pair)[0][:,:k]
                b = np.vstack([forward([v])[0][:,:k] for v in pair])
                pilots.append(dict(question=i,menu=k,max_gap=float(abs(a-b).max()),
                             paired=a.argmax(1).tolist(),single=b.argmax(1).tolist()))
        dump(dest/"pilot.json",pilots)
        print("pilot",pilots,flush=True)
        t0 = time.monotonic()
        tokens,seconds,low = 0,0.,mem
        with (dest/"raw.jsonl").open("x") as f:
            for i,t in enumerate(inputs):
                if i%8==0:
                    shared = bool(shared or assigned_busy())
                for k in (2,4):
                    pair = prompts(t,k)
                    z,n,dt,free = forward(pair)
                    tokens += sum(n)
                    seconds += dt
                    low = min(low,free)
                    print(json.dumps(dict(i=i,k=k,logits=z[:,:k].tolist(),tokens=n,
                                          seconds=dt,shared=shared),allow_nan=False),file=f,flush=True)
                if i%12==0 or i==len(inputs)-1:
                    print("done",i+1,"of",len(inputs),tokens,round(seconds,2),flush=True)
    end = time.monotonic()
    work = dict(unique=len(inputs),prompts=4*len(inputs),batches=2*len(inputs),tokens=tokens,
                pilot_prompts=16,pilot_batches=12,pilot=pilots,shared=shared,
                forward_s=seconds,loop_s=end-t0,load_s=ready-start,wall_s=end-start,
                minimum_free_mib=low,peak_mib=torch.cuda.max_memory_allocated()/MIB,
                reserved_mib=torch.cuda.max_memory_reserved()/MIB)
    dump(dest/"work.json",work)
    print("seconds",seconds,end-start,"MiB",work["peak_mib"])
    seal(dest,version,pin)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","models","questions","pin","dest"):
        p.add_argument(name,type=str if name=="pin" else Path)
    p.add_argument("--shared",action="store_true")
    run(**vars(p.parse_args()))
