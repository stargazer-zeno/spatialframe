"""Audit frozen development changes by view and side. Invoke with pair run and new output.

For binary human items re-score the same fixed images with both option orders.
Align scores by semantic answer and keep the original Agent baseline fixed.
These post-hoc counterfactuals do not select a checkpoint or access official test.
"""
import gzip
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter
import numpy as np
import torch
from safetensors.torch import load_file
import native_language_pair as pair
from native_chain_scores import rotations

d,t,shared=pair.d,pair.t,pair.shared


def run(src,out):
    out.mkdir(parents=True,exist_ok=False)
    cfg=d.load(src/"protocol.json");seed=cfg["seed"];s=str(seed)
    base=Path(d.load(t.J/"resources.json")["run"])
    items=t.j.public_rows(t.j.OLD,"dev");gold=shared.targets(items,"dev")
    buf=gzip.decompress((t.J/s/"dev_predictions.json.gz").read_bytes())
    d.check(hashlib.sha256(buf).hexdigest()==d.load(t.J/"blind_freeze.json")["predictions"][s],"Agent archive")
    arch=json.loads(buf)
    d.check([r["id"] for r in arch]==[i["id"] for i in items],"Misaligned archive")
    hm=[j for j,i in enumerate(items) if i["category"]=="human"]
    d.check(all([o.split(".",1)[1].strip().lower() for o in items[j]["options"]]==["left","right"] for j in hm),"Unexpected human task")
    preds={};summary={}
    for m in ("RL","CE"):
        path=src/m/"dev_predictions.json"
        d.check(d.sha(path)==d.load(path.parent/"freeze.json")["predictions"],"Blind prediction binding")
        rr=d.load(path);d.check([r["id"] for r in rr]==[i["id"] for i in items],"Wrong dev IDs")
        preds[m]=[r["answer"] for r in rr]
        counts={};harmed=set()
        for j in hm:
            old=arch[j]["agent"];new=preds[m][j];y=gold[j]
            tag="fixed" if old!=y and new==y else "harmed" if old==y and new!=y else "unchanged"
            if tag=="harmed":harmed.add(j)
            for k in ("all","marked" if arch[j]["available"] else "raw","left" if y==0 else "right"):
                counts.setdefault(k,Counter())[tag]+=1
        summary[m]=counts
    d.immutable(out/"observed.json",summary)
    ev=t.j.joint.evidence_map(t.j.DEV_PUBLIC/"public_evidence.json",items,"dev",d.load(base/"study_freeze.json")["assets"]["development_public_sha256"])
    rows=d.rows_for(items,t.j.score_rows(t.j.OLD,"dev",items,seed),ev,seed)
    selected=[items[j] for j in hm]
    views=pair.make_views(selected,[rows[j] for j in hm])
    weights=d.load(t.j.OLD/"protocol.json")["weights"]
    adapter=next(a for a in weights["adapters"] if a["seed"]==seed);p=Path(adapter["adapter"])
    d.check(d.sha(p)==cfg["adapter"],"SFT identity")
    d.immutable(out/"protocol.json",dict(code=d.sha(__file__),parent=d.sha(src/"protocol.json"),arms={m:d.sha(src/m/"freeze.json") for m in preds},scope="all binary human dev; original/swap plus mean aligned change; diagnostic only"))
    model,proc,gpu=pair.smoke.load_new_model(weights["base"],p.parent)
    pair.copy_start(model,p.parent,"reference_copy")
    def score():
        result=[]
        with torch.no_grad():
            for v in views:
                scores=[]
                for _,order,opts in rotations(v["options"]):
                    z=np.asarray(pair.smoke.forward(model,proc,dict(v,options=opts)).tolist())
                    aligned=np.empty_like(z);aligned[order]=z
                    scores.append(aligned.tolist())
                result.append(scores)
        return np.array(result)
    ref=score()
    hist=d.load(src/"reference.json")["dev"]
    d.check(np.array_equal(ref[:,0],np.array([hist[j] for j in hm])),"Reference replay")
    counts={}
    for m in ("RL","CE"):
        name=m.lower()+"_pair";dest=src/m/name
        model.load_adapter(str(dest),adapter_name=name,is_trainable=False);model.set_adapter(name);model.eval()
        disk=load_file(str(dest/"adapter_model.safetensors"))
        rp={k:p for k,p in model.named_parameters() if "."+name+"." in k}
        d.check(len(rp)==len(disk)==112 and d.sha(dest/"adapter_model.safetensors")==d.load(src/m/"freeze.json")["adapter"],"Weight identity")
        for k,param in rp.items():param.data=disk[k.replace("."+name+".",".")].to(device=param.device,dtype=torch.float32)
        change=score()-ref;result=[]
        for i,j in enumerate(hm):
            b=np.array(rows[j]["base_logits"])
            ans=[t.j.old.evidence.choose(b+z,items[j]["options"]) for z in (change[i,0],change[i,1],change[i].mean(0))]
            d.check(ans[0]==preds[m][j],"Original decision replay")
            result.append(dict(id=items[j]["id"],original=ans[0],swapped=ans[1],averaged=ans[2],change=change[i].tolist()))
        d.immutable(out/(m+".json"),result)
        counts[m]={k:sum(int(v[k]==gold[j]) for v,j in zip(result,hm,strict=True)) for k in ("original","swapped","averaged")}
        counts[m]["order_disagreements"]=sum(v["original"]!=v["swapped"] for v in result)
    d.immutable(out/"swap_metrics.json",dict(n=len(hm),gpu=gpu,counts=counts))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
