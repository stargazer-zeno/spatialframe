"""Fit and seal MQ21 fold-local models before scoring.

Usage: python -B scripts/mq21_fit.py MQ16 MQ17 MQ20 NEW_DIRECTORY.
All offsets and signed views are learned strictly inside outer training folds.
Each single-image prediction uses an unperturbed MQ16 vector at test time.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, verify
from mq16_features import MODES, SEED
from mq20_score import validate
from mq21_data import align, hand_views

FOLDS = (0,1,2,3)
TRANSFER = ("base","plus","minus","penalty","hand","neighbor","mean","mismatch")
OBSERVE = ("base","calibrated","five","five_fit","plus","minus","hand","neighbor","mean")


def affine(x,y):
    a, b = x.ravel(), y.ravel()
    scale = ((a-a.mean())**2).sum()
    slope = (a-a.mean()) @ (b-b.mean()) / scale if scale > 1e-12 else 0.
    return np.array([b.mean()-slope*a.mean(),slope])


def project(x,params):
    return params[0] + x * params[1]


def signals(view):
    """For either vectors or scores. Subtractions cancel any common intercept."""
    o, r, c = view[:,0], view[:,1], view[:,2]
    return {"plus":c-r, "hand":o-r, "neighbor":o-c, "mean":(r+c)/2-o}


def incremental(train, y, test):
    """Residualize each contrast on the original, using the same train-only fit."""
    a, b = train[:,0], test[:,0]
    target = np.broadcast_to(y[:,None],a.shape)
    fit = affine(a,target)
    residual = target-project(a,fit)
    pool = lambda u: (u[:,0]+2*u[:,1]+2*u[:,2])/5
    avg = affine(pool(train),target)
    info = {"calibrated":fit, "five_fit":avg}
    pred = dict(base=b, calibrated=project(b,fit), five=pool(test),
                five_fit=project(pool(test),avg))
    hold = signals(test)
    for name,t in signals(train).items():
        line = affine(a,t)
        r = t-project(a,line)
        energy = (r*r).sum()
        gamma = max(0.,float((r*residual).sum()/energy)) if energy > 1e-12 else 0.
        step = gamma*(hold[name]-project(b,line))
        info[name] = np.r_[line,gamma]
        pred[name] = pred["calibrated"]+step
        if name=="plus":
            pred["minus"] = pred["calibrated"]-step
    return pred, info


def heads_for(params, group):
    return params["train_"+"".join(map(str,group))][:-2]


def observe(view, y, local_folds, held, params):
    """Use only heads trained on disjoint fold sets for all auxiliary regressions."""
    train = local_folds != held
    pred = np.full(view.shape[:-1],np.nan)
    others = tuple(k for k in FOLDS if k!=held)
    for k in FOLDS:
        # k == held uses three training folds. Others use only the two remaining folds.
        h = heads_for(params, [j for j in others if j!=k])
        use = local_folds == k
        pred[use] = view[use]@h[:-1]+h[-1]
    require(np.isfinite(pred).all(), "projection")
    return incremental(pred[train],y[train],pred[~train])


def rotate(groups):
    """Match an unrelated training image, keeping two option orders together."""
    width = max(Counter(groups).values())
    order = np.argsort(groups,kind="stable")
    donor = np.empty_like(order)
    donor[order] = np.roll(order,width)
    require(np.all(groups!=groups[donor]), "matching would share a prompt")
    return donor


def design(x,y,loc,direction,penalty=False):
    """Weighted rows for a free intercept and an unchanged prior scale.

    The two original order rows contribute half a unit each. When there
    is a signed view, give it half of each corresponding original weight.
    Pure quadratic rows have no intercept, no label and no centering.
    """
    n = len(x)
    labels = np.repeat(y,2)
    if direction is None:
        return (x.reshape(n*2,-1), labels, np.full(2*n,.5), np.ones(2*n))
    require(direction.shape == x[loc].shape and len(set(loc)) == len(loc), "invalid mask rows")
    weight = np.full((n,2),.5)
    if not penalty:
        weight[loc] = .25
    extra = direction if penalty else x[loc]+direction
    features = np.concatenate([x,extra],axis=0).reshape(-1,x.shape[2])
    tag = np.zeros(len(loc)*2) if penalty else np.repeat(y[loc],2)
    return (features,np.r_[labels,tag],np.r_[weight.ravel(),np.full(len(tag),.25)],
            np.r_[np.ones(2*n),np.full(len(tag),float(not penalty))])


def solve(x,y,loc,direction,penalty=False):
    """Eliminate the intercept and solve the ridge system in sample space."""
    m = x.mean(axis=1)
    s2 = np.sum((m-m.mean(axis=0))**2)/len(m)
    require(np.isfinite(s2) and s2>0, "feature scale")
    features,labels,weight,bias = design(x,y,loc,direction,penalty)
    mass = weight*bias
    require(abs(mass.sum()-len(y))<1e-10, "wrong question weights")
    center = mass@features/len(y)
    target = float(mass@labels/len(y))
    a = (features-bias[:,None]*center)*np.sqrt(weight[:,None])
    b = (labels-target*bias)*np.sqrt(weight)
    gram = a@a.T
    gram.flat[::len(gram)+1] += s2
    w = a.T@np.linalg.solve(gram,b)
    intercept = target-center@w
    e = weight*(features@w+bias*intercept-labels)
    err = max(abs(e@bias), np.linalg.norm(features.T@e+s2*w)/np.sqrt(s2))
    require(err < 1e-7 and np.isfinite(err), "normal equations")
    return np.r_[w,intercept],float(err)


def transfer(x,y,folds,prompts,ids,view,held,base):
    tr = folds!=held
    keep = tr[ids]
    loc = np.searchsorted(np.flatnonzero(tr),ids[keep])
    require(np.array_equal(np.flatnonzero(tr)[loc],ids[keep]),"bad hand mapping")
    diff = signals(view[keep])
    diff["minus"] = -diff["plus"]
    diff["penalty"] = diff["plus"]
    diff["mismatch"] = diff["plus"][rotate(prompts[ids[keep]])]
    heads, errors = {"base":base}, {}
    for name in TRANSFER[1:]:
        heads[name],errors[name] = solve(x[tr],y[tr],loc,diff[name],name=="penalty")
    return heads,errors


def run(a,d,t,out):
    previous = validate(a,t/"fit")
    rows,index,y,folds,archives,_ = verify(a)
    prompts = np.array([r["question"] for r in rows])
    items,ids,_,geometry = align(d,rows,index,folds)
    out.mkdir()
    seal = dict(seed=SEED, plan=previous["plan"], photos=geometry,
                previous=digest(t/"fit/seal.json"), sources=previous["sources"],
                numpy=np.__version__, python=sys.version.split()[0],
                code={f:digest(Path(__file__).with_name(f)) for f in ("mq21_fit.py","mq21_data.py")},
                files={},models={})
    for model,(h,*_) in archives.items():
        tick=time.monotonic()
        view=hand_views(d,model,items)
        x=np.stack([h[MODES.index(k),:,-1].astype(float) for k in ("native","swap")],axis=1)
        predictions={k:np.full((len(ids),2),np.nan) for k in OBSERVE}
        single={k:np.full((len(rows),2),np.nan) for k in TRANSFER}
        params, errors={},[]
        with np.load(t/"fit"/f"{model}.parameters.npz",allow_pickle=False) as frozen:
            for k in FOLDS:
                observed, coefficients = observe(view,y[ids],folds[ids],k,frozen)
                for name, score in observed.items():
                    predictions[name][folds[ids]==k] = score
                params.update({f"observe_{k}_{name}":v for name,v in coefficients.items()})
                base=heads_for(frozen,[j for j in FOLDS if j!=k])
                heads,residuals=transfer(x,y,folds,prompts,ids,view,k,base)
                errors.append(max(residuals.values()))
                for name,w in heads.items():
                    params[f"head_{k}_{name}"] = w
                    single[name][folds==k] = x[folds==k]@w[:-1]+w[-1]
                print(model,k,int((folds[ids]!=k).sum()),round(time.monotonic()-tick,1),flush=True)
        for name,arrays in [("observe",predictions),("single",single),("params",params)]:
            require(all(np.isfinite(v).all() for v in arrays.values()),"missing output")
            file=out/f"{model}.{name}.npz"
            np.savez(file,**arrays)
            seal["files"][file.name]=digest(file)
        seal["models"][model]=dict(residual=max(errors),seconds=time.monotonic()-tick,
                                   interventions=digest(d/model/"seal.json"))
    dump(out/"seal.json",seal)
    print(out/"seal.json",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("a","d","t","out"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    run(args.a,args.d,args.t,args.out)
