"""Diagnose synchronized supervision on sealed GigaHands identity-only features.

Run python scripts/mq9_probe.py RUN PREVIOUS NEW_OUTPUT. See the frozen protocol in
reports/mirrorqa_views. Writes out-of-fold predictions, fitted heads, and metrics.
MirrorQA training labels and VISOR contact labels are used for transfer scoring only.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from mq8_data import DATA, digest, checked, dump, read
from mq8_read import read_scores, targets, teacher
from mq9_fetch import SESSIONS
from mq9_views import LIMIT_US

MODES = ("single","sham","sync")
PENALTY = .01
SEED = 20261225


def identity_data(run,loc):
    rows = checked(run,"public.jsonl","inputs.seal.json")
    truth = checked(run,"sides.jsonl","labels.seal.json")
    coords = checked(run,"regions.jsonl","pose.seal.json")
    for name in ["inputs","pose","labels"]:
        assert json.loads((run/(name+".seal.json")).read_bytes())["source"]==digest(run/"pairs.json")
    assert len(rows)==len(truth)==len(coords) and len(rows)%2==0
    assert [r['id'] for r in rows]==[r['id'] for r in truth]==[r['id'] for r in coords]
    assert all(set(r)=={"image","id","sha"} for r in rows)
    assert all(r["points"][0][0]<r["points"][1][0] for r in coords)
    seal = json.loads((loc/"seal.json").read_bytes())
    for name,h in seal["files"].items():
        assert digest(loc/name)==h
    config = json.loads((loc/"config.json").read_bytes())
    assert config["identity_only"] and not config["external"]
    assert config["labels"][6:]==["Red","red","Blue","blue"]
    assert config["public"]==digest(run/"public.jsonl") and config["regions"]==digest(run/"regions.jsonl")
    index = {r["id"]:i for i,r in enumerate(rows)}
    assert len(index)==len(rows)==seal["n"] and seal["inputs"]==2*len(rows)
    scores = np.full((len(rows),2),np.nan)
    for rec in checked(loc,"logits.jsonl","seal.json"):
        assert rec['image_id']==rec['id'] and rec['view'] in ("idn0","idn1")
        i,j = index[rec['id']], int(rec['view'][-1])
        assert np.isnan(scores[i,j])
        v = rec["scores"]
        scores[i,j] = (-1)**j*(np.logaddexp(*v[8:10])-np.logaddexp(*v[6:8]))
    assert np.isfinite(scores).all()
    return rows,truth,np.array([r['points'] for r in coords]),scores,config


def features(loc,rows):
    with np.load(loc/"features.npz",allow_pickle=False) as f:
        assert list(f["ids"])==[r["id"] for r in rows]
        x = f["idn0"].astype(float)
        assert len(x)==len(rows) and np.isfinite(x).all()
    return x


def grouping(truth):
    keys,groups = set(),defaultdict(list)
    for i in range(0,len(truth),2):
        r,t = truth[i:i+2]
        a = (r["session"],r["seq"],r["frame"])
        assert a==(t["session"],t["seq"],t["frame"]) and a not in keys
        keys.add(a)
        assert r["camera"]!=t["camera"] and r["left"] in (0,1) and t["left"]==1-r["left"]
        assert 0<=r["lag_us"]==t["lag_us"]<=LIMIT_US
        groups[a[0],a[1],r["camera"],t["camera"],r["left"]].append(i)
    sham = np.arange(1,len(truth),2)
    mixed = np.zeros(len(sham),bool)
    for key,g in groups.items():
        assert len(g)>=2 and sorted(g,key=lambda i:truth[i]["frame"])==g
        rows = np.array(g)//2
        sham[rows] = np.roll(sham[rows],len(g)//2)
        mixed[rows] = (*key[:-1],1-key[-1]) in groups
    assert sorted(sham)==list(range(1,len(truth),2))
    assert np.all(sham!=np.arange(1,len(truth),2))
    return sham,mixed


def normalize(x,mu):
    x = x-mu
    return x/np.maximum(1e-12,np.linalg.norm(x,axis=1,keepdims=True))


def objective(w,x,offset,sign,paired):
    margin = sign*(offset+x@w)
    ce = np.logaddexp(0,-margin)
    if paired:
        v = 2*ce.reshape(-1,2)
        z = logsumexp(v,axis=1,keepdims=True)
        loss = .5*(z-np.log(2)).mean()
        weight = 2*np.exp(v-z).ravel()
    else:
        loss = ce.mean()
        weight = 1.
    grad = x.T@(-weight*sign*expit(-margin))/len(ce)
    return loss+.5*PENALTY*(w@w), grad+PENALTY*w


def fit(x,base,y,mode,pairs,sham):
    a = np.flatnonzero(pairs)*2
    b = sham[pairs] if mode=="sham" else a+1
    assert sorted(b)==list(a+1) and np.all(y[a]!=y[b])
    ix = np.column_stack([a,b]).ravel()
    mu = x[np.sort(ix)].mean(0)
    train = normalize(x[ix],mu)
    opt = minimize(objective,np.zeros(x.shape[1]),jac=True,
                   args=(train,base[ix],2*y[ix]-1,mode!="single"),
                   method="L-BFGS-B",options={"maxiter":300,"ftol":1.e-12,"gtol":1.e-8})
    if not opt.success:
        raise RuntimeError(opt.message)
    return mu,opt.x,int(opt.nit)


def measure(pred,y,persons,mixed):
    view = pred==y
    good = view.reshape(-1,2).all(1)
    wrong = (~view).reshape(-1,2).all(1)
    rates = np.array([good[persons==i].mean() for i in range(len(SESSIONS))])
    return dict(correct=int(view.sum()),pairs=int(good.sum()),neither=int(wrong.sum()),
                flips=int(np.sum(pred[::2]!=pred[1::2])),mixed=int(good[mixed].sum()),
                larger_x=int(pred.sum()),macro=float(rates.mean())),rates


def interval(d):
    rng = np.random.default_rng(SEED)
    means = rng.choice(d,size=(10000,len(d)),replace=True).mean(1)
    return dict(pp=100*float(d.mean()),ci_pp=(100*np.quantile(means,[.025,.975])).tolist(),
                win=int(np.sum(d>0)),tie=int(np.sum(d==0)),loss=int(np.sum(d<0)))


def transfer(prev,name,config,heads,vis,save):
    src = prev/"visor" if vis else prev
    loc = prev/(name+("_vis" if vis else ""))
    prefix = "visor" if vis else "mirror"
    other = json.loads((loc/"config.json").read_bytes())
    for key in ["model","revision","metadata","labels","ids","pixels","dtype","thinking"]:
        assert config[key]==other[key]
    rows,use,original,_,scores = read_scores(src,loc,external=vis)
    h = features(loc,rows)
    act,prior = scores.mean(2).T
    act = (act>0).astype(int)
    if vis:
        raw = read(src/"frames.jsonl")
        assert digest(src/"frames.jsonl")==json.loads((src/"inputs.seal.json").read_bytes())["source"]
        assert [r["id"] for r in raw]==[r["id"] for r in rows] and np.all(use)
        y = np.array([["left","right"].index(r["contact_side"]) for r in raw])
        side = np.array([int(sum(r["left_box"][::2])>sum(r["right_box"][::2])) for r in raw])
    else:
        y = targets(rows,DATA)
        side = teacher(src,[r["id"] for r in rows],use)
    results = {}
    for mode in ("frozen",*MODES):
        score = prior
        if mode in heads:
            mu,w = heads[mode]
            score = prior+normalize(h,mu)@w
        ident = (score>0).astype(int)
        answer = np.where(use,act^ident,original[:,0])
        save[prefix+"_"+mode] = np.column_stack([ident,answer])[use].astype(int)
        hit = answer==y
        groups = {}
        for k in [0,1]:
            g = side==k
            groups[str(k)] = dict(n=int(g.sum()),identity=int((ident[g]==k).sum()),
                                  answer=int(hit[g].sum()))
        action_ok = (act^side)==y
        ident_ok = ident==side
        assert np.all(hit[use]==(action_ok[use]==ident_ok[use]))
        results[mode] = dict(n=len(rows),used=int(use.sum()),correct=int(hit.sum()),
                             covered=int(hit[use].sum()),left_index=groups,
                             action=int((use & action_ok).sum()),
                             both=int((use & action_ok & ident_ok).sum()),
                             double_error=int((use & ~action_ok & ~ident_ok).sum()))
    return results


def evaluate(root,prev,name,out):
    run = root/"pilot"
    fixed = root/"fixed"
    rows,t,points,scores,config = identity_data(run,root/name)
    fr,ft,fp,fs,fc = identity_data(fixed,root/(name+"_fixed"))
    assert (config["model"],config["revision"])==(fc["model"],fc["revision"])
    assert not {r["sha"] for r in rows} & {r["sha"] for r in fr}
    key = lambda r:(r["session"],r["seq"],r["frame"])
    assert not set(map(key,t)) & set(map(key,ft))
    x = features(root/name,rows)
    xf = features(root/(name+"_fixed"),fr)
    y = np.array([r["left"] for r in t])
    yf = np.array([r["left"] for r in ft])
    subjects = np.array([SESSIONS.index(r["session"]) for r in t[::2]])
    subf = np.array([SESSIONS.index(r["session"]) for r in ft])
    assert len(set(subjects))==len(SESSIONS)
    assert all(np.mean(yf[subf==i])==.5 for i in set(subf))
    sham,mixed = grouping(t)
    fixed_points = fp.reshape(len(ft),4)
    coords = points.reshape(len(t),4)
    base = scores.mean(1)
    folds = subjects//2
    observed = np.ones(len(t),bool)
    blocks = list(dict.fromkeys((r["session"],r["seq"]) for r in t))
    # Descriptive exclusion of sequences flagged in the pre-inference spot check.
    flags = {("p008-cleaning",1),("p008-cleaning",4),("p041-plant-2",0),("p013-tablet",0)}
    for i,r in enumerate(t):
        observed[i] = (r["session"],r["seq"]) not in flags
    assert observed[::2].tolist()==observed[1::2].tolist()
    save = dict(sham=sham,folds=folds,y=y,y_fixed=yf)
    methods = ("camera","xy",*MODES)
    oof = {m:np.full(len(t),np.nan) for m in methods}
    more = {m:np.full(len(ft),np.nan) for m in methods}
    oof["frozen"] = base
    more["frozen"] = fs.mean(1)
    iterations = []
    heads = {}
    for fold in (0,1,2,3,4):
        train = folds!=fold
        test = np.repeat(~train,2)
        hold = subf//2==fold
        assert not set(subjects[train]) & (set(subjects[~train])|set(subf[hold]))
        counts = defaultdict(int)
        for r in np.array(t,dtype=object)[~test]:
            counts[r["camera"]] += 2*r["left"]-1
        for data,mask,dst in [(t,test,oof),(ft,hold,more)]:
            dst["camera"][mask] = [1 if counts[r["camera"]]>=0 else -1
                                   for r in np.array(data,dtype=object)[mask]]
        for m in methods[1:]:
            pos = m=="xy"
            if fold==4 and pos:
                continue
            mu,w,n = fit(coords if pos else x, np.zeros_like(base) if pos else base,
                         y,"single" if pos else m,train,sham)
            iterations.append(n)
            save[f"{m}_{fold}_mu"] = mu
            save[f"{m}_{fold}_w"] = w
            if fold==4:
                heads[m] = mu,w
            else:
                h = coords if pos else x
                hf = fixed_points if pos else xf
                oof[m][test] = (0 if pos else base[test])+normalize(h[test],mu)@w
                more[m][hold] = (0 if pos else fs[hold].mean(1))+normalize(hf[hold],mu)@w
    perf,per = {},{}
    for m in oof:
        assert np.isfinite(oof[m]).all() and np.isfinite(more[m]).all()
        save["oof_"+m] = oof[m]
        save["fixed_"+m] = more[m]
        v = oof[m]>0
        perf[m],per[m] = measure(v,y,subjects,mixed)
        good = (v==y).reshape(-1,2).all(1)
        perf[m]["sensitivity"] = int(good[observed[::2]].sum())
        hit = (more[m]>0)==yf
        perf[m]["fixed"] = int(hit.sum())
        perf[m]["fixed_macro"] = float(np.mean([hit[subf==i].mean() for i in set(subf)]))
        perf[m]["fixed_sides"] = [int(hit[yf==i].sum()) for i in (0,1)]
    report = dict(people=len(set(subjects)),pairs=len(subjects),mixed=int(mixed.sum()),
                  segments=len(blocks),sensitivity=int(observed.sum()//2),
                  color_flips=int(((scores[:,0]>0)!=(scores[:,1]>0)).sum()),
                  fixed=len(ft),fixed_people=len(set(subf)),model=config["model"],metrics=perf,
                  deltas={m:interval(per["sync"]-per[m]) for m in ["single","sham","frozen"]},
                  max_iterations=max(iterations),heads=len(iterations))
    for vis in (False,True):
        report["visor" if vis else "mirror"] = transfer(prev,name,config,heads,vis,save)
    np.savez(out/(name+".npz"),**save)
    return report


def passes(row):
    diffs = [row["deltas"][k] for k in ["single","sham"]]
    mirror = row["mirror"]
    vis = row["visor"]
    ident = lambda m:sum(v["identity"] for v in vis[m]["left_index"].values())
    return (all(v["pp"]>2 and v["ci_pp"][0]>0 for v in diffs)
            and mirror["sync"]["correct"]>mirror["single"]["correct"]
            and ident("sync")>=ident("single"))


def run(root,previous,out):
    import scipy
    import sys
    out.mkdir()
    metric = {name:evaluate(root,previous,name,out) for name in ["q8","q4"]}
    metric["advance"] = all(passes(metric[m]) for m in ("q8","q4"))
    dump(out/"metrics.json",metric)
    dump(out/"seal.json",dict(files={f.name:digest(f) for f in out.iterdir()},
         code=digest(Path(__file__)),gold=digest(DATA/"train_gold.jsonl"),
         python=sys.version,numpy=np.__version__,scipy=scipy.__version__,seed=SEED,
         supervision={s:digest(root/s/"labels.seal.json") for s in ["pilot","fixed"]},
         transfer={s:digest(previous/s/"seal.json") for s in ["q8","q4","q8_vis","q4_vis"]},
         inputs={s:digest(root/s/"seal.json") for s in ["q4","q8","q4_fixed","q8_fixed"]}))
    print("advance",metric["advance"])
    for m in ["q8","q4"]:
        for k,v in metric[m]["metrics"].items():
            print(m,k,"pairs",v["pairs"],"macro",round(v["macro"],4),"fixed",v["fixed"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    run(a.run,a.previous,a.out)
