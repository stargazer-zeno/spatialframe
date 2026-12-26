"""Extract three depths and six token scores from frozen MirrorQA answers.

One CUDA device. Run mq16_features.py PLAN MODEL NEW_OUT. Inputs are the
public plan and immutable image/weight assets. No use of the target file.
"""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import time

from mq8_data import checked, digest, dump, IMAGES
from mq10_crops import REVISIONS

MODES = ("native","swap","word","text","h","r","v")
TOKENS = ("A","B","Left","left","Right","right")
PIXELS = [65536,196608]
SEED = 20261226
BATCH = 8


def prompt(r,mode):
    if mode=="word":
        return r["question"]+"\nAnswer with one word indicating the person's anatomical side."
    opts = r["options"]
    if mode=="swap":
        opts = ["A"+opts[1][1:], "B"+opts[0][1:]]
    return "\n".join([r["question"],*opts,"Answer with the option letter only."])


def view(im,mode):
    from PIL import Image
    op = {"r":Image.Transpose.ROTATE_180,"h":Image.Transpose.FLIP_LEFT_RIGHT,
          "v":Image.Transpose.FLIP_TOP_BOTTOM}
    return im.transpose(op[mode]) if mode in op else im


def run(plan,path,out):
    import torch
    import numpy as np
    import transformers
    from PIL import Image, __version__ as pil_version
    start = time.monotonic()
    out.mkdir()
    rows = checked(plan,"public.jsonl","seal.json")
    n = len(rows)
    assert n == 1072 and n%BATCH==0
    assert all(set(r)=={"name","sha","question","options"} and
               Path(r["name"]).name==r["name"] for r in rows)
    assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>55*1024**3
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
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
    pro.tokenizer.padding_side="left"
    pro.image_processor.size["shortest_edge"]=PIXELS[0]
    pro.image_processor.size["longest_edge"]=PIXELS[1]
    ids = [pro.tokenizer.encode(t,add_special_tokens=False) for t in TOKENS]
    assert all(len(a)==1 for a in ids) and len({a[0] for a in ids})==len(TOKENS)
    model = cls.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                                attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    W = model.get_output_embeddings().weight[[a[0] for a in ids]].float().detach()
    L = model.config.text_config.num_hidden_layers
    depths = [L//2,3*L//4,L]
    dump(out/"config.json",dict(model=path.name,revision=rev,torch=torch.__version__,
        transformers=transformers.__version__,python=sys.version.split()[0],pillow=pil_version,
        device=torch.cuda.get_device_name(),host=os.uname().nodename,pid=os.getpid(),
        batch=BATCH,pixels=PIXELS,modes=MODES,labels=TOKENS,depths=depths,ids=ids,seed=SEED,
        dtype="bfloat16",attention="sdpa",jobs=digest(plan/"public.jsonl"),code=digest(Path(__file__))))
    shape = (len(MODES),n,len(depths),W.shape[-1])
    h = np.empty(shape,dtype=np.float16)
    z = np.empty((len(MODES),n,len(ids)),dtype=np.float32)
    costs = {m:dict(tokens=0,visual=0,seconds=0.) for m in MODES}
    template = {"enable_thinking":False} if path.name=="Qwen3.5-4B" else {}
    tick = time.monotonic()
    with torch.inference_mode():
        for a in range(0,n,BATCH):
            chunk = rows[a:a+BATCH]
            pics = []
            for r in chunk:
                b=(IMAGES/"images"/r["name"]).read_bytes()
                if sha256(b).hexdigest()!=r["sha"]:
                    raise ValueError("image mismatch")
                with Image.open(io.BytesIO(b)) as im:
                    pics.append(im.convert("RGB"))
            for j,m in enumerate(MODES):
                before = time.monotonic()
                imgs = [] if m=="text" else [view(pic,m) for pic in pics]
                texts = []
                for r in chunk:
                    chat = ([dict(type="image")] if imgs else [])+[dict(type="text",text=prompt(r,m))]
                    texts.append(pro.apply_chat_template([dict(role="user",content=chat)],
                                  tokenize=False,add_generation_prompt=True,**template))
                x=pro(text=texts,images=imgs or None,padding=True,return_tensors="pt").to("cuda")
                assert x["attention_mask"][:,-1].all()
                counts=(x["input_ids"]==model.config.image_token_id).sum(1)
                if imgs:
                    assert (counts>0).all() and torch.equal(counts,x["image_grid_thw"].prod(1)//pro.image_processor.merge_size**2)
                else:
                    assert not counts.any()
                y=model.model(**x,use_cache=False,output_hidden_states=True)
                assert len(y.hidden_states)==L+1
                last=y.last_hidden_state[:,-1].float()
                parts=[y.hidden_states[k][:,-1].float() for k in depths[:2]]+[last]
                h[j,a:a+BATCH]=torch.stack(parts,1).half().cpu().numpy()
                z[j,a:a+BATCH]=(last@W.T).cpu().numpy()
                costs[m]["tokens"]+=int(x["attention_mask"].sum())
                costs[m]["visual"]+=int(counts.sum())
                costs[m]["seconds"]+=time.monotonic()-before
                del x,y,parts,last
            if a%(BATCH*10)==0 or a+BATCH==n:
                print("rows",a+BATCH,n,"inference seconds",round(time.monotonic()-tick,1),flush=True)
    assert np.isfinite(z).all() and np.isfinite(h).all()
    np.save(out/"scores.npy",z)
    np.save(out/"states.npy",h)
    dump(out/"cost.json",costs)
    dump(out/"seal.json",dict(n=n,contexts=n*len(MODES),seconds=time.monotonic()-start,
        peak=torch.cuda.max_memory_allocated(),
        files={s:digest(out/s) for s in ("config.json","scores.npy","states.npy","cost.json")}))
    print("sealed",n,len(MODES),depths)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","model","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.plan,a.model,a.out)
