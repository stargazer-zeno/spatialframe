"""MQ184 exact testing under paired missingness and sign corruption.

python -B scripts/mq184_stats.py PANEL PIN FIT FIT_PIN NEW_DIR
Both methods see the same corruption pattern. Products only combine cameras.
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from mq184_data import receipt, versions, read, require, sign, same, dump, digest
from mq184_fit import code, A, P

NAMES = ("B","D","R","S","Y","T","F","Swap","Late")
FACTORS = np.asarray(list(itertools.product((-1,0,1),repeat=2)))
SCENARIOS = ("stress","perfect","p0","p10","p30","p50","onlyL","onlyR","none","jointFlip")
LR = ("LR_reverse","LR_same","all")
GROUPS = dict(LR_reverse=(0,2),LR_same=(0,2),all=(0,2),sparse_reverse=(0,2),sparse_same=(0,2),
              any_reverse=(0,2),any_same=(0,2),strong=(0,2),
              LM_reverse=(0,1),LM_same=(0,1),MR_reverse=(1,2),MR_same=(1,2))


def sources():
    return code()+[digest(Path(__file__))]


def law(key):
    require(key in SCENARIOS,"scenario")
    if key in ("onlyL","onlyR","none","perfect"):
        target = dict(onlyL=[1,0],onlyR=[0,1],none=[0,0],perfect=[1,1])[key]
        return (FACTORS==target).all(1).astype(float)
    p = P if key in ("stress","jointFlip") else int(key[1:])/100
    if key=="jointFlip":
        n = (FACTORS!=0).sum(1)
        flipped = (FACTORS<0).sum(1)
        same_error = (flipped==n)*p+(flipped==0)*(1-p)
        prob = A**n*(1-A)**(2-n)*same_error
    else:
        prob = np.where(FACTORS==0,1-A,np.where(FACTORS<0,A*p,A*(1-p))).prod(1)
    require(abs(prob.sum()-1)<1e-12 and (prob>=0).all(),"observation law")
    return prob


def directions(d,b):
    """Build pre-corruption terms per leg, then classify all nine states."""
    a = b["amplitude"]
    s = d["s"]
    require(a.shape==(*s.shape[:2],5,2),"signed coefficients")
    parts = [s*0,s*a[:,:,0],s*a[:,:,1],.6*s*a[:,:,0],
             d["y"]*a[:,:,2],d["delayed"]*a[:,:,3],s*a[:,:,4],
             s[...,::-1]*a[:,:,1],d["delayed"]*a[:,:,1]]
    base = b["base"][:,:,0]
    votes = np.empty((*base.shape,len(parts),len(FACTORS)),dtype=np.int8)
    for j,delta in enumerate(parts):
        votes[:,:,j] = sign(base[...,None]+delta@FACTORS.T)
    none = (FACTORS==0).all(1).argmax()
    same(votes[...,none],np.broadcast_to(sign(base)[...,None],votes[...,none].shape))
    return votes


def joint(ok,body,pair,prob):
    """Outputs per-row joint success, overlap with R, and camera-only summaries."""
    i,j = pair
    gate = body[:,i]&body[:,j]
    hit = np.einsum("nvmk,k->nvm",ok,prob)
    common = np.einsum("nvmk,k->nvm",ok&ok[:,:,2:3],prob)
    cross = hit[:,i]*hit[:,j]
    both = cross*gate[:,None]
    overlap = common[:,i]*common[:,j]*gate[:,None]
    require((overlap<=both+1e-12).all() and (overlap<=both[:,2:3]+1e-12).all(),"paired event")
    return both,overlap,cross,hit[:,i]+hit[:,j],gate


def per_subject(g,v):
    return np.stack([v[g==i].mean(0) for i in np.unique(g)])


def uncertainty(delta):
    require(delta.shape==(13,),"primary people")
    w = np.random.default_rng(20270102).integers(13,size=(10000,13))
    means = delta[w].mean(1)
    flips = np.array(list(itertools.product((-1,1),repeat=13)))
    stats = abs((flips*delta).sum(1))
    return dict(interval_pp=np.percentile(means,[2.5,97.5]).tolist(),
                flip_p=float(np.mean(stats>=abs(delta.sum())-1e-10)),
                range_pp=[float(delta.min()),float(delta.max())],
                win=int(sum(delta>1e-10)),tie=int(sum(abs(delta)<=1e-10)),
                loss=int(sum(delta< -1e-10)),delta_pp=delta.tolist())


def section(metrics,mask,ids,primary=False):
    both,overlap,camera,singles,gate = (x[mask] for x in metrics)
    g = ids[mask]
    macro = 100*per_subject(g,both)
    total = both.sum(0)
    correct = total[2]-overlap.sum(0)
    lost = total-overlap.sum(0)
    np.testing.assert_allclose(correct-lost,total[2]-total,atol=1e-8)
    record = dict(n=len(g),people=len(macro),body_both=int(gate.sum()),
        expected=total.tolist(),macro_pct=macro.mean(0).tolist(),camera_both=camera.sum(0).tolist(),
        camera_single=singles.sum(0).tolist(),gain_R=correct.tolist(),loss_R=lost.tolist())
    if primary:
        record["subjects"] = macro.tolist()
        record["comparisons"] = {NAMES[j]:uncertainty(macro[:,2]-macro[:,j]) for j in (0,1,3,4,5,6)}
    return record


def score(d,e,b):
    votes = directions(d,b)
    target = sign(e["target"])
    body = sign(b["base"][...,1])==target[...,1]
    ok = votes==target[:,:,0,None,None]
    result = dict(methods=NAMES,scenarios={},coverage={})
    traces = {}
    for key in SCENARIOS:
        prob = law(key)
        metrics = joint(ok,body,(0,2),prob)
        full = key=="stress"
        out = {name:section(metrics,e[name],d["subject"],full and name=="LR_reverse")
               for name,pair in GROUPS.items() if pair==(0,2) and (full or name in LR)}
        if full:
            traces = dict(joint=metrics[0],overlap=metrics[1])
            for pair in ((0,1),(1,2)):
                alt = joint(ok,body,pair,prob)
                for name,views in GROUPS.items():
                    if views==pair:
                        out[name] = section(alt,e[name],d["subject"])
        n = (FACTORS!=0).sum(1)
        result["coverage"][key] = np.bincount(n,weights=prob,minlength=3).tolist()
        result["scenarios"][key] = out
        if key=="none":
            same(metrics[0],np.repeat(metrics[0][:,:1],len(NAMES),axis=1))
        r = out["LR_reverse"]
        require(abs(r["expected"][0]-5518)<1e-6 and r["body_both"]==16720,"frozen reference")
        print(key,*(round(t,3) for t in r["macro_pct"]))
    return result,traces


def main(panel,pin,run,fit,out):
    receipt(panel,pin,versions())
    require(receipt(run,fit,code())["parent"]==pin,"source")
    result,trace = score(read(panel/"train.npz"),read(panel/"eval.npz"),read(run/"learned.npz"))
    out.mkdir()
    np.savez(out/"expected.npz",**trace)
    with (out/"results.json").open("x") as stream:
        print(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False),file=stream)
    dump(out/"seal.json",dict(panel=pin,fit=fit,code=sources(),
                              files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print("score",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k,t in (("panel",Path),("pin",str),("run",Path),("fit",str),("out",Path)):
        p.add_argument(k,type=t)
    main(**vars(p.parse_args()))
