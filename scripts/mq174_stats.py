"""Fixed MQ174 comparisons on the common cohort, including every fallback.

Called by mq174_score on frozen predictions and training references. Summaries
separate direct tool comparisons, final answers, and grouped uncertainty.
"""
from itertools import product
import numpy as np
from mq77_policy import require
from mq174_policy import METHODS

SEED=20270102
PAIRS=("RS","RH","RC","RB","RI","BI","BC","BH","CH","IC")


def grouped(delta,groups):
    """Exact two-sided sign flips of net group changes and cluster bootstrap."""
    _,ix=np.unique(groups,return_inverse=True)
    sizes=np.bincount(ix)
    change=np.bincount(ix,weights=delta).astype(int)
    require(0<len(sizes)<=13 and len(ix)==len(delta) and
            np.isin(delta,[-1,0,1]).all(),"group scope")
    active=change[change!=0]
    choices=tuple(product((-1,1),repeat=len(active)))
    simulated=np.array(choices,dtype=int)@active
    p=float(np.mean(abs(simulated)>=abs(sum(delta))))
    draws=np.random.default_rng(SEED).integers(len(sizes),size=(10000,len(sizes)))
    pp=100*change[draws].sum(1)/sizes[draws].sum(1)
    leave=int(sum(delta))-change
    return dict(active_groups=len(active),p=p,ci95_pp=np.percentile(pp,[2.5,97.5]).tolist(),
                net_leave_one=[int(leave.min()),int(leave.max())] if len(leave)>1 else None)


def pairs(a,b,group,active,first,second):
    """a,b include original fallbacks. Common counts exclude both fallbacks."""
    d=a.astype(int)-b.astype(int)
    usable=active[:,first]&active[:,second]
    switch=usable&(d!=0)
    return dict(fix=int(sum(d>0)),harm=int(sum(d<0)),net=int(sum(d)),
                changed_groups=len(set(group[d!=0])),common=int(sum(usable)),
                both_wrong=int(sum(usable&~a&~b)),final_both_wrong=int(sum(~a&~b)),
                joint_fix=int(sum(usable&(d>0))),joint_harm=int(sum(usable&(d<0))),
                joint_groups=len(set(group[switch])),other_net=int(sum(d[~usable])))


def subsets(x):
    ix=x["main"]
    step=x["category"][ix]=="step"
    unlinked=~x["shared"][ix]
    common=(x["tools"][:,1]*x["tools"][:,3])!=0
    return dict(main=np.ones(len(ix),bool),step=step,board=~step,common=common,
                unlinked=unlinked,unlinked_step=unlinked&step,unlinked_board=unlinked&~step,
                linked=~unlinked,all_tools=(x["tools"]!=0).all(1))


def evaluate(x,y,base):
    main=x["main"]
    answer=x["answer"]
    hit=answer==y[:,None,None]
    require(answer.shape==(61,6,3) and len(main)==18 and np.isin(y,[-1,1]).all(),"scope")
    require((answer[main]==answer[main,:,:1]).all() and (answer[main]!=0).all(),"shared answers")
    outside=np.ones(61,bool)
    outside[main]=False
    require((answer[outside]==x["votes"][outside,None,:]).all(),"outside intervention")
    rows={}
    for k,j in zip(METHODS,range(len(METHODS))):
        a=hit[:,j]
        delta=a.astype(int)-hit[:,0].astype(int)
        rows[k]=dict(correct=a.sum(0).tolist(),correct609=(base+delta.sum(0)).tolist(),
                     missed_by_all=int((~a.any(1)).sum()),
                     explicitly_wrong_by_all=int((~a.any(1)&(answer[:,j]!=0).all(1)).sum()),
                     unanswered=(answer[:,j]==0).sum(0).tolist(),
                     fixed=(delta>0).sum(0).tolist(),harmed=(delta<0).sum(0).tolist())
    result=dict(models=["q4","q8","iv"],all61=rows,sections={},
                seed=SEED,reps=10000)
    for label,mask in subsets(x).items():
        take=main[mask]
        group=x["group"][take]
        ok=hit[take,:,0]
        live=x["tools"][mask]!=0
        methods={}
        for j,k in enumerate(METHODS):
            covered=live[:,j]
            methods[k]=dict(n_tool=int(sum(covered)),correct_tool=int(sum(covered&ok[:,j])),
                            wrong_tool=int(sum(covered&~ok[:,j])),correct=int(sum(ok[:,j])),
                            correct_fallback=int(sum(~covered&ok[:,j])))
        contrasts={}
        for pair in PAIRS:
            i,j=map(METHODS.index,pair)
            r=pairs(ok[:,i],ok[:,j],group,live,i,j)
            if label=="main":
                r.update(grouped(ok[:,i].astype(int)-ok[:,j].astype(int),group))
            contrasts[pair]=r
        require(contrasts["RS"]["net"]==contrasts["RB"]["net"]+contrasts["RC"]["net"],
                "complementary routes")
        result["sections"][label]=dict(n=len(take),groups=len(set(group)),methods=methods,pairs=contrasts)
    by=result["sections"]
    for k in PAIRS:
        for f in ("net","fix","harm","joint_fix","joint_harm","common"):
            require(by["main"]["pairs"][k][f]==sum(by[s]["pairs"][k][f] for s in ("step","board")),
                    "cue partition")
    return result
