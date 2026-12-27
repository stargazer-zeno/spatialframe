"""Check MQ82 optimizer bounds, cancellation, exact structure and saved deployments.

python -B scripts/mq82_check.py DATA FIT RESULTS NEW_JSON
Recompute sufficient statistics without using training or prediction helpers.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from mq8_data import dump,digest
from mq61_score import array
from mq77_inputs import seal,load,MODELS
from mq77_policy import require
from mq82_fit import INPUTS
from mq82_score import FIT,KEYS

NOTE = "d2aab67ab3e25d8ed8d7f8092192dbe683dc0961e696c635de49ec5532dc5b6f"
PAIRS = np.array(list(product((-1,1),repeat=2)))
SIGNS = np.column_stack((PAIRS,PAIRS.prod(1)))


def terms(row,name,i,j):
    p = row["p"]
    m = np.tanh(row["a"][np.arange(len(p)),i]/2)
    d = np.tanh(row["d"][np.arange(len(p)),j]/2)
    v = np.zeros((len(p),3,6))
    v[:,0,0] = m
    v[:,0,1] = d*p
    v[:,1,2] = p
    v[:,1,3] = m*d
    if name == "I":
        v[:,0,4],v[:,1,5] = p,m
    else:
        v[:,2,4],v[:,2,5] = d,p*m
    if name == "F":
        v[:,:2] = 0
    return v


def evaluate(data,name,w):
    observed = np.column_stack((data["h"]*data["y"],data["h"],data["y"]))
    base = .5*(w@w)
    grad = w.copy()
    jumps = np.zeros((len(observed),6))
    for i,j in product(range(2), repeat=2):
        features = terms(data,name,i,j)
        eta = features@w
        if name in ("J","R"):
            normalizer = np.logaddexp.reduce(eta@SIGNS.T,axis=1)
            expect = np.exp(eta@SIGNS.T-normalizer[:,None])@SIGNS
            for t in range(2):
                jumps += features[:,t]*observed[:,t,None]/2
        else:
            normalizer = np.logaddexp(eta,-eta).sum(1)
            if name=="F":
                normalizer -= 2*np.log(2)
            if name=="I":
                normalizer -= np.log(2)
            expect = np.tanh(eta)
        base += (normalizer-(eta*observed).sum(1)).sum()/4
        grad += ((expect-observed)[:,:,None]*features).sum((0,1))/4
    return base,grad,jumps


def certify(data,name,w,mix,record):
    k = 5 if name=="R" else 0
    cost,g,jump = evaluate(data,name,w)
    require(np.all((mix>=0)&(mix<=1)) and mix.sum() <= k+1e-10,"dual feasibility")
    change = jump@w
    worst = sum(sorted([max(0,z) for z in change],reverse=True)[:k])
    np.testing.assert_allclose([cost,worst],[record["base"],record["extra"]],atol=1e-9,rtol=0)
    grad = g+mix@jump
    gap = worst-mix@change+np.linalg.norm(grad)**2/2
    require(-1e-9 <= gap <= 1e-6,"certificate")
    return float(max(0,gap))


def collapse(data,weights):
    """Numerical witness for a global optimizer with no standalone action term."""
    from scipy.optimize import brentq,linprog
    p = data["p"]
    aligned = p == data["h"]
    require(aligned.sum()==82 and len(p)==84,"identity support")
    beta = brentq(lambda b:84*np.tanh(b)+b-70,0,5,xtol=1e-14)
    w = np.array([0.,0.,beta,0.,*weights["F"][4:]])
    _,g,jump = evaluate(data,"R",w)
    live = np.array([0,1,3])
    column = jump[aligned][:,live].T
    M = np.vstack([column,np.ones(aligned.sum())])
    rhs = np.r_[-g[live],5.]
    # Maximize slack on both box bounds for all 82 eligible weights.
    n = int(aligned.sum())
    limits = np.column_stack((np.vstack((-np.eye(n),np.eye(n))),np.ones(2*n)))
    opt = linprog(np.r_[np.zeros(n),-1.],A_ub=limits,b_ub=np.r_[np.zeros(n),np.ones(n)],
                  A_eq=np.column_stack((M,np.zeros(4))),b_eq=rhs,bounds=(0,1),method="highs")
    if not opt.success:
        return dict(feasible=False,status=int(opt.status))
    mix = np.zeros(len(p))
    mix[aligned] = np.clip(opt.x[:-1],0,1)
    mix *= 5/max(5,mix.sum())
    change = jump@w
    np.testing.assert_allclose(change,np.where(aligned,2*beta,-2*beta),atol=1e-12,rtol=0)
    residual = np.linalg.norm(g+mix@jump)
    gap = 10*beta-mix@change+residual**2/2
    require(-1e-9 <= gap <= 1e-8 and residual < 1e-7,"structural witness")
    zero = w.copy()
    zero[2] = brentq(lambda b:84*np.tanh(b)+b-80,0,5)
    _,g0,_ = evaluate(data,"J",zero)
    slack = min(mix[aligned].min(),1-mix.max())
    margin = np.linalg.norm(np.linalg.pinv(M),ord=np.inf)
    return dict(feasible=True,beta=beta,weights=w.tolist(),residual=float(residual),
                no_flip_gradient=float(np.linalg.norm(g0)),slack=float(slack),
                rank=int(np.linalg.matrix_rank(M)),pinv_inf=float(margin),
                gap_bound=float(max(0,gap)),weight_sum=float(mix.sum()),
                max_abs_distance_to_fit=float(np.max(np.abs(weights["R"]-w))))


def replay(v,keys,saved,weights,summary):
    use = v["use"]
    keep = keys["ref"][use]!=0
    p = v["p"]
    y,h = keys["y"][use],keys["ref"][use]
    gap, answers, counts = 0., {}, {}
    for schedule,(i,j) in enumerate([tuple(v["start"].T),*product(range(2),repeat=2)]):
        first = np.sign(v["a"][np.arange(len(p)),i])
        require(np.isin(first,[-1,1]).all(),"first tie")
        post = {}
        reconstructed = {}
        for name in ("R","I","J","F","T","O","A","P"):
            if name in ("A","P"):
                arm = first if name=="P" else np.sign(v["a"].sum(1))
                side = p
            else:
                if name=="O":
                    orig = post["R"]
                    # Probability of two events under their product of marginals.
                    q = np.column_stack([orig[:,PAIRS[:,0]==a].sum(1)*
                                         orig[:,PAIRS[:,1]==b].sum(1) for a,b in PAIRS])
                    for a,b in [(0,3),(1,2)]:
                        error = np.abs((q[:,a]-q[:,b])-(orig[:,a]-orig[:,b]))
                        gap = max(gap,float(error.max()))
                else:
                    scores = terms(v,name,i,j) @ weights[name] @ SIGNS.T
                    q = np.exp(scores-np.logaddexp.reduce(scores,axis=1)[:,None])
                post[name] = q
                np.testing.assert_allclose(q,saved[name+"_q"][:,schedule],atol=2e-13,rtol=0)
                prob = q[:,0]+q[:,3]
                final = np.where(prob>.5,1,-1)
                final[abs(prob-.5)<=5e-13] = (first*p)[abs(prob-.5)<=5e-13]
                best = np.where(final==1,q[:,3]-q[:,0],q[:,1]-q[:,2])
                side = np.where(abs(best)<=1e-12,p,np.sign(best))
                arm = side*final
            np.testing.assert_array_equal(np.column_stack((arm,side)),saved[name][:,schedule])
            prediction = v["fallback"].copy()
            prediction[use] = arm*side
            reconstructed[name] = prediction
            record = summary["policies"][name]
            require((prediction==keys["y"]).sum()==record["all"][schedule],"full")
            if schedule==0:
                answers[name] = prediction
                for tag,m in [("matched",keep),("strict",keys["strict"][use])]:
                    a_ok = arm[m]==y[m]*h[m]
                    h_ok = side[m]==h[m]
                    matched = record[tag]
                    require((a_ok & h_ok).sum()==matched["both"] and
                            (~a_ok & ~h_ok).sum()==matched["cancel"],"intermediate")
        for k in ("F","O","J","T","I","A","P"):
            counts.setdefault(k,[]).append(int((reconstructed[k]!=reconstructed["R"]).sum()))
    require(gap<1e-12,"marginal identity")
    return dict(answer_changes_from_R=counts,max_pair_gap_error=gap,
                deployments=len(keys["y"])*5*len(answers),
                same_answer_checks=len(p)*5*2)

def recalc(x,y,group,expect):
    objs = sorted(set(group))
    delta = x.astype(int)-y.astype(int)
    count = np.array([sum(group==v) for v in objs])
    totals = np.array([sum(delta[group==v]) for v in objs])
    require(sum(delta>0)==expect["gain"] and sum(delta<0)==expect["harm"],"pairing")
    draws = np.random.default_rng(20261227).integers(len(objs),size=(10000,len(objs)))
    values = 100*totals[draws].sum(1)/count[draws].sum(1)
    np.testing.assert_allclose(np.percentile(values,[2.5,97.5]),expect["ci"],atol=1e-10)


def recount_bounds(keys,visible,saved,summary):
    ix = visible["use"]
    mask = keys["ref"][ix]!=0
    common = ix[mask]
    ref,y = keys["ref"][common],keys["y"][common]
    for k,record in summary["against"].items():
        all_hits, lab_hits, swapped = [],[],[]
        for name in ("R",k):
            pred = visible["fallback"].copy()
            z = saved[name][:,0]
            pred[ix] = z.prod(1)
            all_hits.append(pred==keys["y"])
            lab_hits.append((z[mask,1]==ref)&(z[mask,0]==y*ref))
            swapped.append((z[mask,1]!=ref)&(z[mask,0]!=y*ref))
        recalc(*all_hits,keys["noun"],record["full"])
        recalc(*lab_hits,keys["noun"][common],record["both"])
        # Dynamic program, each image has original and swapped interpretations.
        diff = lab_hits[0].astype(int)-lab_hits[1]
        alt = swapped[0].astype(int)-swapped[1]
        for direction in (-1,1):
            best = np.zeros(len(common)+1)
            for u,v in zip(diff*direction,alt*direction):
                before = best.copy()
                best += u
                best[1:] = np.maximum(best[1:],before[:-1]+v)
            for limit in (1,5,10,len(y)):
                require(direction*best[limit]==record["sensitivity"]["ranges"][str(limit)][int(direction>0)],
                        "uncertainty bounds")


def run(root,trained,results,out):
    note = Path(__file__).resolve().parents[1]/"reports/mq82_paths/diagnostic.md"
    require(digest(note)==NOTE,"supplement")
    for folder,pin in [(root/"inputs",INPUTS),(root/"keys",KEYS),(trained,FIT)]:
        seal(folder,pin)
    stats = load(results)
    info = load(trained/"fit.json")
    require(stats["fit"]==FIT,"result version")
    final = {}
    for k in MODELS:
        source,visible = [array(root/"inputs"/f"{k}_{tag}.npz") for tag in ("source","transfer")]
        key = array(root/"keys"/f"{k}_score.npz")
        weights,saved = [array(trained/f"{k}_{tag}.npz") for tag in ("model","pred")]
        gaps = {name:certify(source,name,weights[name],weights[name+"_mix"],record)
                for name,record in info[k]["losses"].items()}
        match = replay(visible,key,saved,weights,stats["models"][k])
        recount_bounds(key,visible,saved,stats["models"][k])
        result = collapse(source,weights)
        final[k] = dict(bounds=gaps,replay=match,structure=result,
                        paired_intervals=14,budget_intervals=28)
        print(k,result,match,sep="\n")
    dump(out,final)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","trained","results","out"):
        cli.add_argument(name,type=Path)
    run(**vars(cli.parse_args()))
