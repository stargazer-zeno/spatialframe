"""Exercise the four-slot templates on frozen MQ143 training text, CPU only.

python -B scripts/mq143_tokens.py MODEL INPUT PIN MQ8 MODELS NEW
No image files, model weights or labels are read. Pose legends are conditional.
"""
import argparse
from collections import Counter
import os
from pathlib import Path

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq140_tokens import setup, letter_tokens
from mq143_frames import PLAN
import mq143_slots as api


def frozen(src,pin):
    require(seal(src,pin)["plan"]==digest(PLAN),"plan")
    return load(src/"roster.json")


def check(tok,template,text):
    prefix=template(text)
    require(prefix.count(text)==1,"template did not preserve source")
    ids=tok.encode(prefix,add_special_tokens=False)
    for letter,target in zip("ABCD",range(32,36),strict=True):
        full=tok.encode(prefix+letter,add_special_tokens=False)
        require(full==ids+[target],"context-dependent answer suffix")
    return dict(text=api.req.checksum(text),encoded=api.req.checksum(ids),length=len(ids))


def main(model,src,pin,teacher,models,out):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    import torch, transformers
    torch.set_num_threads(1)
    roster=frozen(src,pin)
    tok,template,rev,_=setup(model,teacher,models)
    require(letter_tokens(tok)==[32,33,34,35] and rev==api.REVISIONS[model],"model revision")
    columns=api.columns(model)
    require([tok.encode(c,add_special_tokens=False) for c in api.COLUMNS]==[[t] for t in columns],
            "native column vocabulary")
    stats=Counter()
    records=[]
    for r in roster:
        item,part=api.prepare(r["question"],r["options"])
        direct,=api.prompts(item,model)
        expected=r["question"]+"\n"+"".join(f"{chr(65+i)}. {s}\n" for i,s in enumerate(r["options"]))
        require(direct==expected+"Answer with the option letter only.","native order")
        texts=[direct]
        if part:
            stats[part]+=1
            require(api.prompts(item,model,part,1,"anonymous")==[direct]*2,"anonymous changed text")
            legends=api.prompts(item,model,part,1,"mapped")
            require(legends==api.prompts(item,model,part,-1,"mapped")[::-1] and legends[0]!=legends[1]
                    and all(t.endswith("\n"+direct) for t in legends),"mapping")
            texts.extend(legends)
        else:
            stats["directions"]+=1
        results=[check(tok,template,t) for t in texts]
        stats["native"]+=1
        stats["conditional"]+=len(results)-1
        stats["suffixes"]+=4*len(results)
        records.append(dict(uid=r["uid"],templates=results))
    summary=dict(model=model,revision=rev,torch=str(torch.__version__),transformers=transformers.__version__,
                 columns=columns,counts=stats,min_length=min(t["length"] for r in records for t in r["templates"]),
                 max_length=max(t["length"] for r in records for t in r["templates"]))
    out.mkdir()
    dump(out/"summary.json",summary)
    dump(out/"texts.json",records)
    dump(out/"seal.json",dict(input=pin,code=digest(Path(__file__)),adapter=digest(Path(api.__file__)),
          files={f.name:digest(f) for f in out.iterdir()}))
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=api.REVISIONS)
    for name in ("src","pin","teacher","models","out"):
        p.add_argument(name,type=str if name=="pin" else Path)
    main(**vars(p.parse_args()))
