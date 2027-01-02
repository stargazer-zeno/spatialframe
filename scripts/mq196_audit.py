"""Audit all MQ196 answer counts, anatomical transfers and paired intervals.

python -B scripts/mq196_audit.py RUNS RUN BLIND_PIN SCORE_PIN NEW_JSON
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
from mq196_lock import TAGS, OLD, code as locked, archive, read
from mq196_score import NAMES, PAIRS, code


def groups_for(d,q,t):
    n = len(t)
    yield "eligible",np.ones(n,bool)
    if q:
        yield "unlinked",d["unlinked"]
    for key in ("part","category"):
        col = d[key][d["main"]]
        for label in set(col):
            yield key+"_"+str(label),col==label
    yield "axes_agree",t[:,0]==t[:,1]
    yield "axes_differ",t[:,0]!=t[:,1]


def votes(two,four,b,c,cat):
    delta = [two[0,1]-two[0,0],two[1,0]-two[1,1]]
    q = int(sum(delta)>0)
    chosen = []
    for row in (four[0],four[1,::-1]):
        wins = [i for i in range(4) if all(row[i]>row[k] for k in range(4) if i!=k)]
        chosen.append(wins[0] if wins else -1)
    f = chosen[0] if chosen[0]==chosen[1] and chosen[0] in (0,1) else -1
    seq = [b,c,(b,c)[q],c if delta[0]>0 else b,c if delta[1]>0 else b,
           (c,b)[q],(b,c,0)[f],b if f>=0 else 0,c if f>=0 else 0,c if cat=="board" else b]
    return seq,q,f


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
    two,four = read(folder,meta["parent"])
    lookup = array(folder/"panel/rows.npz")
    recorded = load(folder/"scored/results.json")
    summary = load(folder/"blind/recount.json")
    same(recorded["order"],list(NAMES))
    require(recorded["primary"]==["173_rgb","eligible","Q-B",0],"primary")
    masks = array(folder/"scored/hits.npz")
    result = {}
    for q,tag in enumerate(TAGS):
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
        old = array(prev/"blind"/(tag+".npz"))["tools"]
        same(lookup[tag],v["lookup"])
        rows = [votes(two[i],four[i],old[j,OLD.index("B")],old[j,OLD.index("C")],
                      p["category"][ix[j]]) for j,i in enumerate(lookup[tag])]
        a = np.array([x[0] for x in rows])
        same([x[1] for x in rows],v["q"])
        same([x[2] for x in rows],v["f"])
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
        for policy,key in (("Q","q"),("Four","f")):
            z = v[policy]
            same(z.shape,(10000,len(ix)))
            same((z==-1).sum(0),10000*(v[key]==-1))
            strata = list(zip(p["part"][ix],p["category"][ix],strict=True))
            for val in set(strata):
                sub = [i for i,x in enumerate(strata) if x==val]
                same(z[:,sub].sum(1),v[key][sub].sum())
            dist = data["shuffle"][policy]
            h0,h1,hf = [hit[ix,j,0] for j in (0,1,-1)]
            totals = np.where(z==0,h0,np.where(z==1,h1,hf)).sum(1)
            same(np.percentile(totals,[2.5,97.5]),dist["interval"])
            same(totals.mean(),dist["mean"])
            same((z!=v[key]).any(0).sum(),dist["choices_moved"])
            same(((z!=v[key])&(a[:,0]!=a[:,1])).any(0).sum(),dist["answers_moved"])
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
