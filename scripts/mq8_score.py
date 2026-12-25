"""Score sealed training probes and optional transfer without retraining.

Run from repository root: python -B scripts/mq8_score.py RUN NEW_DIR [--visor].
Outputs aggregate metrics and per-source diagnostic counts. The frozen script
never selects a seed or hyperparameter. All reported intervals are descriptive.
"""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from mq8_data import DATA, digest, dump, read
from mq8_read import read_scores, teacher, targets


def wilson(s,n):
    z=1.959963984540054
    p=s/n
    a=p+z*z/(2*n)
    b=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [float((a-b)/(1+z*z/n)),float((a+b)/(1+z*z/n))]


def rate(mask):
    k,n=int(np.sum(mask)),len(mask)
    return dict(k=k,n=n,rate=k/n,ci=wilson(k,n))


def perf(pred,y):
    hits=pred==y
    counts=[]
    for target in (0,1):
        sel=y==target
        counts.append([int(hits[sel].sum()),int(sel.sum())])
    return dict(**rate(hits),per_side=counts,
                balanced=float(np.mean([s/n for s,n in counts])) if all(n for s,n in counts) else None,
                right=int(pred.sum()))


def paired(delta, n_samples=10000):
    # Each source contributes one value (averaged over training seeds).
    assert delta.ndim==1 and len(delta)>0
    rng=np.random.default_rng(20261225)
    samples=rng.choice(delta,size=(n_samples,len(delta)),replace=True).mean(1)
    return dict(pp=float(100*delta.mean()),ci_pp=(100*np.quantile(samples,[.025,.975])).tolist())


def decomposition(act,ident,target,left):
    # act = selected index, ident = index estimated to be anatomical left.
    truth=target^left
    a=act==truth
    b=ident==left
    final=(act^ident)==target
    assert np.all(final==(a==b))
    return dict(n=len(a),action=int(a.sum()),identity=int(b.sum()),both=int((a&b).sum()),
                double_error=int((~a&~b).sum()),final=int(final.sum()),
                only_action_wrong=int((~a&b).sum()),only_id_wrong=int((a&~b).sum()),
                perfect_action=int(b.sum()),perfect_id=int(a.sum()))


def historical(rows,regions,y,act,ident,z):
    source=Path("data/annotations/pipeline_1k_v1")
    pid={r["image_sha256"]:r["pair_id"] for r in read(source/"inputs.jsonl")
         if r["frame"]=="body" and r["accepted"] and r["split"]=="train"}
    geometry={r["pair_id"]:r["geometry"] for r in read(source/"review_geometry.jsonl")}
    count=Counter()
    matches=[]
    examples=[]
    for i,r in enumerate(rows):
        g=geometry.get(pid.get(r["sha"]))
        if not g or not g.get("human_review"):
            continue
        f=g["human_review"]["confirmed_fields"]
        if not f["answerable"] or not f["pair_verified"] or g["target_box"]!=f["target_box"]:
            continue
        count["reviewed"]+=1
        info=dict(id=r['id'],pair=pid[r["sha"]],reviewed=True)
        examples.append(info)
        if g["body_identity"].lower()!=["left","right"][y[i]]:
            count["different_identity"]+=1
            continue
        points=regions[i]["points"]
        if not points:
            count["not_detected"]+=1
            continue
        x,y0,u,v=f["target_box"]
        hit=[k for k,(px,py) in enumerate(points) if x<=px<=u and y0<=py<=v]
        count["centers_in_box_"+str(len(hit))]+=1
        if len(hit)==1:
            left=hit[0]^int(y[i])
            info.update(target=hit[0],teacher_left=int(z[i]),left=left)
            matches.append((i,left))
    res={"counts":dict(count),"matched":examples}
    if matches:
        ii,ll=np.array(matches).T
        res["teacher_side_match"]=int((z[ii]==ll).sum())
        res["student_before"]=decomposition(act[ii],ident[ii],y[ii],ll)
        res["tool_before"]=decomposition(act[ii],z[ii],y[ii],ll)
    return res


def science(root,location,y):
    rows,mask,options,word,colors=read_scores(root,location)
    z=teacher(root,[r['id'] for r in rows],mask)
    native,swap=options.astype(int).T
    direct=word>0
    hit=direct==y[:,None]
    orig,other=hit[:,0],hit[:,1:]
    act,ident=(colors.mean(axis=2)>0).astype(int).T
    h=dict(original=perf(native,y),rotated=perf(swap,y),
           changed=rate(native!=swap),both_wrong=rate((native!=y)&(swap!=y)),
           both_correct=rate((native==y)&(swap==y)),
           correct_by_side=[rate(((native==y)&(swap==y))[y==l]) for l in (0,1)],
           words=perf(direct[:,0],y),shifted_hits=other.sum(0).tolist(),
           shifted_changes=(direct[:,0:1]!=direct[:,1:]).sum(0).tolist(),
           word_alignment_pp=float(100*(orig.mean()-other.mean())),
           h1=bool(max(rate(native!=swap)["ci"][0],rate((native!=y)&(swap!=y))["ci"][0])>.1))
    h["uncovered_original"]=perf(native[~mask],y[~mask])
    h["covered_original"]=perf(native[mask],y[mask])
    h["color_flip_counts"]=((colors[mask,:,0]>0)!=(colors[mask,:,1]>0)).sum(0).tolist()
    for name,pred in (("pretrained",act^ident),("hard_tool",act^z),("screen",act),
                      ("reverse_screen",1-act)):
        h[name]=dict(all=perf(np.where(mask,pred,native),y),covered=perf(pred[mask],y[mask]))
    h["teacher_agreement"]=int((z[mask]==ident[mask]).sum())
    h["history"]=historical(rows,read(root/"regions.jsonl"),y,act,ident,z)
    return h


def checkfit(loc,run):
    import json
    seal=json.loads((loc/"seal.json").read_bytes())
    assert seal["models"]==84
    for file,h in seal["files"].items():
        assert digest(loc/file)==h
    conf=json.loads((loc/"config.json").read_bytes())
    assert conf["teacher"]==digest(run/"teacher.jsonl")
    assert conf["labels"]==digest(DATA/"train_gold.jsonl")
    return conf


def students(root,model,rows,y):
    loc=root/(model+"_fit")
    conf=checkfit(loc,root)
    assert conf["inputs"]==digest(root/model/"seal.json")
    with np.load(loc/"oof.npz",allow_pickle=False) as f:
        assert list(f["ids"])==[r["id"] for r in rows]
        assert list(f["seeds"])==conf["seeds"] and list(f["arms"])==conf["arms"]
        use=f["valid"]
        folds=f["folds"]
        assert np.array_equal(folds,[r["fold"] for r in rows])
        p=f["pred"]
    assert p.shape==(7,3,len(rows),3) and np.isfinite(p).all()
    assert np.array_equal(use,[bool(s["points"]) for s in read(root/"regions.jsonl")])
    counts={}
    per_item={}
    for arm,score in zip(conf["arms"],p):
        pred=score[:,:,0]>.5
        ok=pred==y
        per_item[arm]=ok.mean(0)
        counts[arm]=dict(seed_hits=ok.sum(1).tolist(),mean=float(ok.mean()),
                         covered=float(ok[:,use].mean()),folds=[float(ok[:,folds==i].mean()) for i in range(4)],
                         recall=[float(ok[:,y==side].mean()) for side in (0,1)])
    pairs={}
    for arm in per_item:
        if arm=="teacher":
            continue
        d=per_item["teacher"]-per_item[arm]
        pairs[arm]=dict(all=paired(d),covered=paired(d[use]),
                        improved=int((d>0).sum()),worse=int((d<0).sum()))
    passed=bool(pairs["answer"]["all"]["ci_pp"][0]>0 and
                all(pairs[k]["all"]["pp"]>0 for k in ["permuted","repeat"]))
    return dict(scores=counts,delta=pairs,passed=passed)



def visor(root,model):
    import torch
    from mq8_visor import center
    from mq8_fit import Head,infer
    import json
    torch.set_num_threads(1)
    vd=root/"visor"
    loc=root/(model+"_vis")
    rows,valid,_,_,colors=read_scores(vd,loc,external=True)
    raw=read(vd/"frames.jsonl")
    assert digest(vd/"frames.jsonl")==json.loads((vd/"inputs.seal.json").read_bytes())["source"]
    assert valid.all() and [r["id"] for r in rows]==[r["id"] for r in raw]
    left=np.array([int(center(r["left_box"])[0]>center(r["right_box"])[0]) for r in raw])
    y=np.array([["left","right"].index(r["contact_side"]) for r in raw])
    x=colors.mean(2)
    act,identity=(x>0).astype(int).T
    res=dict(overall=decomposition(act,identity,y,left),screen_violations=int(left.sum()),
             screen_id=decomposition(act,np.zeros_like(act),y,left),participants={})
    for p in sorted(set(r['participant'] for r in raw)):
        ii=np.array([r['participant']==p for r in raw])
        res['participants'][p]=decomposition(act[ii],identity[ii],y[ii],left[ii])
    res['contact_macro']=float(np.mean([c['action']/c['n'] for c in res['participants'].values()]))
    with np.load(loc/"features.npz",allow_pickle=False) as f:
        assert list(f['ids'])==[r["id"] for r in raw]
        h=torch.tensor(np.stack([f['act0'],f['idn0']],axis=1),dtype=torch.float32)
    states=torch.load(root/(model+"_fit")/"heads.pt",map_location="cpu",weights_only=True)
    res['transfer']={}
    for (k,s,arm),state in states.items():
        if arm=="word":
            continue
        net=Head(h.shape[-1],"cpu")
        avg=state.pop("center")
        net.load_state_dict(state)
        score=infer(net,avg,h,torch.tensor(x,dtype=torch.float32),False)
        d=decomposition((score[:,1]>.5).astype(int),(score[:,2]>.5).astype(int),y,left)
        res["transfer"].setdefault(arm,[]).append(dict(fold=k,seed=s,**d))
    res['means']={k:{m:float(np.mean([v[m] for v in a])) for m in
                     ['action','identity','both','double_error','final']} for k,a in res['transfer'].items()}
    return res


def run(root,out,external):
    rows=read(root/"public.jsonl")
    y=targets(rows,DATA)
    out.mkdir()
    result=dict(n=len(rows),left=int((y==0).sum()),right=int((y==1).sum()),
                coverage=sum(bool(s["points"]) for s in read(root/"regions.jsonl")))
    for m in ("q8","q4"):
        r=dict(base=science(root,root/m,y),supervision=students(root,m,rows,y))
        if external:
            r['visor']=visor(root,m)
        result[m]=r
        print(m,'H1',r["base"]["h1"],'teacher',r["supervision"]["passed"],flush=True)
    result['h1_both']=all(result[m]["base"]["h1"] for m in ("q8","q4"))
    result['h2_both']=all(result[m]["supervision"]["passed"] for m in ("q8","q4"))
    dump(out/"metrics.json",result)
    print((out/"metrics.json").resolve(),digest(out/"metrics.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--visor",action="store_true")
    a=p.parse_args()
    run(a.root,a.output,a.visor)
