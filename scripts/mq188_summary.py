"""Count paired camera and body outcomes by subject and compute frozen contrasts.

Called by mq188_score on verified one-view decisions. Empty groups stay explicit.
"""
import numpy as np
from mq186_stats import NAMES, summarize, quality
from mq187_stats import coupled
from mq188_data import require

PAIRS = {"D-C":(1,0),"D-A":(1,7),"R-D":(2,1),"R-S":(2,3),"D-A_common":(1,7)}
SEED,REPS = 20270102,10000


def interval(diffs,infer):
    if len(diffs)<2 or not infer:
        return None
    draws = np.random.default_rng(SEED).integers(len(diffs),size=(REPS,len(diffs)))
    return np.percentile(np.asarray(diffs)[draws].mean(1),[2.5,97.5]).tolist()


def by_person(pred,c,b,body,subject,reverse,samegroup,full):
    n = len(subject)
    require(pred.shape==(n,2,len(NAMES)) and c.shape==b.shape==body.shape==(n,2)
            and subject.shape==reverse.shape==samegroup.shape==(n,)
            and np.issubdtype(subject.dtype,np.integer) and reverse.dtype==samegroup.dtype==bool
            and not (reverse&samegroup).any() and np.isin(pred,[-1,0,1]).all()
            and np.isin(body,[-1,0,1]).all() and (abs(c)==1).all() and (abs(b)==1).all(),"inputs")
    hit = (pred==c[...,None]).all(1)
    avail = (pred!=0).all(1)
    bh = (body==b).all(1)
    joint = hit&bh[:,None]
    ids = np.unique(subject)

    def section(mask):
        per = {}
        for p in ids:
            ix = mask&(subject==p)
            per[str(p)] = summarize(pred,c,body==b,ix)
        out = dict(per_person=per,pooled=summarize(pred,c,body==b,mask))
        for label,people in (("all",ids),("omit_first",ids[ids!=0])):
            valid = [mask&(subject==p) for p in people]
            valid = [x for x in valid if x.any()]

            def macro(x):
                if not valid:
                    return None
                return np.asarray(100*np.mean([x[t].mean(0) for t in valid],axis=0)).tolist()

            panel = dict(people=len(valid),times=sum(int(x.sum()) for x in valid),
                         body_pct=macro(bh),both_pct=macro(hit),joint_pct=macro(joint),
                         comparisons={})
            for key,(i,j) in PAIRS.items():
                diffs = []
                count = 0
                for p in people:
                    ix = mask&(subject==p)
                    if key=="D-A_common":
                        ix = ix&avail[:,i]&avail[:,j]
                    a,z = hit[ix,i],hit[ix,j]
                    gain = int((a&~z).sum())
                    loss = int((~a&z).sum())
                    if label=="all":
                        per[str(p)][key] = [len(a),int(a.sum()),int(z.sum()),gain,loss]
                    if len(a):
                        diffs.append(100*(gain-loss)/len(a))
                        count += len(a)
                panel["comparisons"][key] = dict(people=len(diffs),times=count,
                   macro_pp=float(np.mean(diffs)) if diffs else None,ci_pp=interval(diffs,full))
            out[label] = panel
        return out

    return dict(methods=list(NAMES),seed=SEED,reps=REPS if full else 0,
                comparison_columns=["times","first","second","gain","loss"],
                reverse=section(reverse),same=section(samegroup),all=section(np.ones(n,bool)))


def diagnostics(z,stable,truth,uv,c,subject):
    result = {}
    for person in [None,*np.unique(subject)]:
        mask = np.ones(len(subject),bool) if person is None else subject==person
        ix = mask.repeat(2)
        d = coupled(z[ix],stable[ix],truth[ix],uv[ix])
        d["direct"] = quality(stable[ix,0,2],c[mask].ravel())
        result["total" if person is None else str(person)] = d
    return result
