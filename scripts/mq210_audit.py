"""Audit all MQ210 answer counts, anatomical transfers and paired intervals.

python -B scripts/mq210_audit.py RUNS RUN BLIND_PIN SCORE_PIN NEW_JSON
Use the opposite historical anchor and reconstruct every row independently.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq77_inputs import load, seal
from mq150_data import run, array
from mq176_audit import region
from mq177_audit import check_dist
from mq180_data import receipt, same, require, dump
from mq181_stats import SCORES
from mq181_data import PRIOR
from mq181_audit import independent
from mq210_apply import code as applied, PHOTO
from mq210_check import TAGS, code as locked, archive
from mq210_score import NAMES, PAIRS, code


def groups_for(d,q,t):
    n = len(t)
    yield "eligible",np.ones(n,bool)
    if q:
        yield "unlinked",d["unlinked"]
    for key in ("part","category"):
        col = d[key][d["main"]]
        for label in set(col):
            yield key+"_"+str(label),col==label
    for j,label in ((0,"D"),(2,"S"),(4,"G"),(6,"old")):
        product = t[:,j]*t[:,j+1]
        yield label+"_agree",product==1
        yield label+"_differ",product==-1


def recompute(joints):
    """Independently expand the cross product for the one-image pass."""
    a = joints[:,:,3]-joints[:,:,2]
    b = joints[:,:,5]-joints[:,:,4]
    d = joints[:,:,1]-joints[:,:,0]
    axis = np.stack([a[:,:,i]*b[:,:,j]-a[:,:,j]*b[:,:,i] for i,j in
                     ((1,2),(2,0),(0,1))],axis=2)
    norm = np.sqrt(np.sum(axis**2,axis=2))
    usable = norm>1e-7
    v = np.sum(axis*d,axis=2)/np.where(usable,norm,1.)
    return np.stack([np.where(usable,v,0.),-d[:,:,2]],2),usable


def counts(r,h,t,v,g):
    same([r["n"],r["groups"]],[len(t),len(set(g))])
    for i,k in enumerate(NAMES):
        a = r["methods"][k]
        active = t[:,i]!=0 if k!="Full" else np.zeros(len(t),bool)
        same(a["correct"],h[:,i].sum(0))
        same(a["unanswered"],np.count_nonzero(v[:,i]==0,axis=0))
        same([a["direct"],a["direct_hits"]],[active.sum(),h[active,i,0].sum()])
        diff = h[:,i].astype(int)-h[:,-1]
        for key,n in (("gain",1),("loss",-1)):
            same(a["vs_full"][key],(diff==n).sum(0))
    for x,y in PAIRS:
        i,j = NAMES.index(x),NAMES.index(y)
        a = r["contrasts"][x+"-"+y]
        delta = h[:,i].astype(int)-h[:,j]
        same(a["changed"],np.count_nonzero(v[:,i]!=v[:,j],axis=0))
        same(a["gain"],np.count_nonzero(delta==1,axis=0))
        same(a["loss"],np.count_nonzero(delta==-1,axis=0))
        if y!="Full":
            keep = (t[:,i]*t[:,j])!=0
            same([a[k] for k in ("common","left","right","common_gain","common_loss")],
                 [keep.sum(),h[keep,i,0].sum(),h[keep,j,0].sum(),
                  (delta[keep,0]>0).sum(),(delta[keep,0]<0).sum()])


def audit(root,folder,pin,score,out):
    prev = run(root,"181_transfer")
    archive(prev)
    meta = receipt(folder/"blind",pin,locked())
    require(receipt(folder/"scored",score,code())["parent"]==pin,"score parent")
    require(receipt(folder/"apply",meta["parent"],applied())["parent"]==PHOTO,
            "prediction source")
    predictions = array(folder/"apply/margins.npz")
    raw = predictions["single"]
    ref,good = recompute(predictions["single_joints"])
    np.testing.assert_allclose(ref,raw[:,:,4:],rtol=0.,atol=1e-12)
    raw[:,:,4:] = ref
    same(NAMES,("DB","DC","SB","SC","GB","GC","B","C","Full"))
    prior = array(prev/"apply/margins.npz")["single"]
    recorded = load(folder/"scored/results.json")
    summary = load(folder/"blind/recount.json")
    same(recorded["order"],list(NAMES))
    require(recorded["primary"]==["173_rgb","eligible","DB-B",0],"primary")
    masks = array(folder/"scored/hits.npz")
    result = {}
    for q,(tag,sl) in enumerate(zip(TAGS,(slice(0,67),slice(67,85)),strict=True)):
        d = array(prev/"panel"/(tag+".npz"))
        original = run(root,tag)
        require(seal(original/"scored",SCORES[q])["blind"]==PRIOR[q],"history")
        seal(original/"blind",PRIOR[q])
        p = array(original/"blind/predictions.npz")
        for k in ("ids","sha","votes","group","category","part","answer"):
            same(p[k],d[k])
        ix = p["main"] if q else np.arange(67)
        same(d["main"],ix)
        if q:
            same(~p["shared"][ix],d["unlinked"])
        same(p["pol"][ix],d["pol"])
        v = array(folder/"blind"/(tag+".npz"))
        for k in ("ids","sha"):
            same(v[k],p[k])
        margins = np.concatenate((raw[:,sl],prior[:,sl,2,1:2],prior[:,sl,1,0:1]),axis=2)
        total = np.sum(margins,axis=0)
        a = np.where(abs(total)>13e-7,np.sign(total),0)*p["pol"][ix,None]
        a[~d["ok"]] = 0
        a[~good[:,sl].all(0),4] = 0
        rec = summary["panels"][tag]
        same(rec["invalid"],(~d["ok"]).sum())
        same(rec["invalid_axis"],(~good[:,sl].all(0)).sum())
        singles = np.sign(margins)*(abs(margins)>1e-7)*p["pol"][ix][None,:,None]
        same(rec["unanimous"],((singles==a[None]).all(0)&(a!=0)).sum(0))
        same(a,v["tools"])
        actual = np.repeat(p["votes"][:,None,:],len(NAMES),axis=1)
        for local,row in enumerate(ix):
            for j,x in enumerate(a[local]):
                if x:
                    actual[row,j] = int(x)
        same(actual,v["answer"])
        hist = (np.load(original/"scored/hits.npy",allow_pickle=False) if q else
                array(original/"scored/hits.npz")["hit"])
        hit = independent(p["answer"],hist,actual,ix)
        same(hit,masks[tag])
        data = recorded["panels"][tag]
        same(len(data["all_rows"]),len(NAMES))
        same([data["all_rows"][k] for k in NAMES],hit.sum(0))
        same(data["n"],len(actual))
        checks = 0
        parts = dict(groups_for(d,q,a))
        require(set(parts)==set(data["sections"]),"scope coverage")
        for name,mask in parts.items():
            row = data["sections"][name]
            if not mask.any():
                same(row["n"],0)
                continue
            ids = ix[mask]
            group = p["group"][ids]
            counts(row,hit[ids],a[mask],actual[ids],group)
            if name in ("eligible","unlinked"):
                draws = region(group)
                rec = summary["panels"][tag][name]
                same(rec["actions"],np.count_nonzero(a[mask],axis=0))
                for left,right in PAIRS:
                    i,j = NAMES.index(left),NAMES.index(right)
                    dif = actual[ids,i]!=actual[ids,j]
                    b = rec["bounds"][left+"-"+right]
                    same(dif.sum(0),b["changed"])
                    same([len(set(group[x])) for x in dif.T],b["groups"])
                    np.testing.assert_allclose(100*dif.sum(0)/len(ids),b["max_pp"],atol=1e-12,rtol=0.)
                    delta = hit[ids,i,0].astype(int)-hit[ids,j,0]
                    check_dist(delta,group,data["paired"][name][left+"-"+right],draws)
                    checks += 1
        result[tag] = dict(answers=int(actual.size),hits=int(hit.size),intervals=checks,
                           scopes=len(parts),eligible=len(ix),outside=len(actual)-len(ix))
    print(result)
    dump(out,dict(parent=score,panels=result))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("root","folder","pin","score","out"):
        cli.add_argument(k,type=str if k in ("pin","score") else Path)
    audit(**vars(cli.parse_args()))
