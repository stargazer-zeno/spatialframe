"""Freeze MQ196 answer variants and within-stratum randomizations before scoring.

python -B scripts/mq196_lock.py RUNS RUN CAPTURE_PIN NEW_DIR
Input consists of model scores and historical predictions without hit masks.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from mq150_data import run, array
from mq180_data import same, require, receipt, dump, digest
from mq181_check import restore
from mq181_stats import sections
from mq193_fit import sources, seal
from mq195_check import TAGS, OLD, BLIND, archive, PHOTO
from mq196_panel import code as inputs
from mq196_capture import code as capture
from mq196_views import decoded, permute, REPS

PANEL = "4e2f1192e6bb67847316d6eadb3551c3105886e2accf0c8757c3ce57599b8a17"
METHODS = ("B","C","Q","First","Second","Flip","Four","MaskB","MaskC","Rule")
NAMES = METHODS+("Full",)
PAIRS = (("Q","B"),("Q","C"),("Q","Full"),("Q","Flip"),("First","Second"),
         ("Four","B"),("Four","MaskB"),("Four","MaskC"),("Four","Full"),
         ("MaskB","B"),("Rule","B"),("Q","Rule"),("B","Full"),("C","Full"))


def code():
    return inputs()+capture()+[PANEL,BLIND]+sources("181_check","181_stats","195_check","196_lock")


def read(folder,pin):
    meta = receipt(folder/"panel",PANEL,inputs())
    require(meta["parent"]==PHOTO,"input source")
    x = folder/"capture"
    require(receipt(x,pin,capture())["parent"]==digest(folder/"panel/questions.json"),"prompt pin")
    n = len(json.loads((folder/"panel/questions.json").read_bytes()))
    lines = [json.loads(k) for k in (x/"raw.jsonl").read_text().splitlines()]
    same([(z["i"],z["k"]) for z in lines],[(i,k) for i in range(n) for k in (2,4)])
    w = json.loads((x/"work.json").read_bytes())
    same([n,n*4,len(lines),sum(sum(z["tokens"]) for z in lines)],
         [w[k] for k in ("unique","prompts","batches","tokens")])
    return [np.array([z["logits"] for z in lines[j::2]],float) for j in (0,1)]


def assign(b,c,category,q,f,m):
    require(b.shape==c.shape==q.shape==f.shape==category.shape==(len(b),) and
            np.isin((b,c),[-1,1]).all() and np.isin(q,[0,1]).all() and
            np.isin(f,[-1,0,1]).all() and m.shape==(len(b),2),"candidates")
    def choose(x):
        return np.where(x,c,b)
    return np.column_stack((b,c,choose(q),choose(m[:,0]>0),choose(m[:,1]>0),
        choose(q==0),np.where(f<0,0,choose(f)),np.where(f<0,0,b),np.where(f<0,0,c),
        choose(category=="board")))


def recount(groups,tools,answers,q,f,margin,orders,choices):
    bounds = {}
    for x,y in PAIRS:
        a,b = [NAMES.index(k) for k in (x,y)]
        dif = answers[:,a]!=answers[:,b]
        bounds[x+"-"+y] = dict(changed=dif.sum(0).tolist(),max_pp=(100*dif.mean(0)).tolist(),
                              groups=[len(set(groups[m])) for m in dif.T])
    def cross(a,k):
        return [[int(((a[:,0]==i)&(a[:,1]==j)).sum()) for j in range(-1,k)] for i in range(-1,k)]
    tied = (choices==-1).any(1)
    stable = choices[:,0]==choices[:,1]
    back = dict(tie=int(tied.sum()),conflict=int((~tied&~stable).sum()),
                motion=int((stable&(choices[:,0]==2)).sum()),
                insufficient=int((stable&(choices[:,0]==3)).sum()))
    same(sum(back.values()),(f<0).sum())
    different = tools[:,0]!=tools[:,1]
    return dict(n=len(q),groups=len(set(groups)),conflicts=int(different.sum()),
                selected_c=int(q.sum()),four_b=int((f==0).sum()),four_c=int((f==1).sum()),
                fallback=back,order2=cross(orders,2),order4=cross(choices,4),
                mean_tie=int((margin.sum(1)==0).sum()),bounds=bounds)


def lock(root,folder,pin,out):
    version = code()
    raw = read(folder,pin)
    decisions = decoded(*raw)
    keys = array(folder/"panel/rows.npz")
    prev = run(root,"181_transfer")
    archive(prev)
    result = dict(order=NAMES,panels={},repetitions=REPS)
    out.mkdir()
    for j,tag in enumerate(TAGS):
        d,old = [array(prev/k/(tag+".npz")) for k in ("panel","blind")]
        ix = d["main"]
        for k in ("ids","sha"):
            same(d[k],old[k])
        same(restore(d["votes"],ix,old["tools"]),old["answer"])
        q,f,m,o,h = [z[keys[tag]] for z in decisions]
        b,c = [old["tools"][:,OLD.index(k)] for k in ("B","C")]
        category,part = d["category"][ix],d["part"][ix]
        tools = assign(b,c,category,q,f,m)
        answer = restore(d["votes"],ix,np.column_stack((tools,np.zeros_like(b))))
        same((b!=c).sum(),(16,2)[j])
        draws = {name:permute(v,category,part) for name,v in (("Q",q),("Four",f))}
        np.savez(out/(tag+".npz"),ids=d["ids"],sha=d["sha"],answer=answer,tools=tools,
                 lookup=keys[tag],q=q,f=f,**draws)
        row = {}
        for name,r in [*sections(d,j),("axes_differ",np.flatnonzero(b!=c))]:
            row[name] = recount(d["group"][ix[r]],tools[r],answer[ix[r]],q[r],f[r],m[r],o[r],h[r])
        result["panels"][tag] = row
        print(tag,{k:v for k,v in row["eligible"].items() if k!="bounds"})
    dump(out/"recount.json",result)
    seal(out,version,pin)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("root","folder","pin","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    lock(**vars(p.parse_args()))
