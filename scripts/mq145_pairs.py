"""Validate and compare complete MirrorQA panels. Used by mq145_audit.

Inputs are a bound roster, official reference records and submissions. The
caller must isolate authorized scoring. No disk access or calls to models here.
"""
from collections import Counter

import numpy as np

from annotation.native_official import score
from mq77_policy import require
from mq133_stats import bounds, REPS, SEED
from mq138_score import exact, holm
from mq139_native import ARMS

MODELS=("q4","q8","iv")
VIEWS=("primary","near","wording","combined")
SECONDARY=("D1","D2","L","X","Max")
CONTRASTS=("M",)+SECONDARY
LETTERS="ABCD"


def validate(rows,submissions):
    """The repository exports question-major order, stricter than keyed scoring."""
    require(set(ARMS)==set(submissions),"arms")
    ids=[r["key"] for r in rows]
    require(len(rows)==len(set(ids))==len({r["uid"] for r in rows})>0,"roster identity")
    for arm,pair in submissions.items():
        require(set(pair)=={"original","circular"},"panels")
        n=sum(len(r["options"]) for r in rows)
        require(len(pair["original"])==len(rows) and len(pair["circular"])==n,"missing orders")
        cursor=0
        for i,r in enumerate(rows):
            width=len(r["options"])
            require(width in (2,4),"option width")
            for j in range(width):
                entry=pair["circular"][cursor]
                require(set(entry)=={"id","shift","prediction"} and entry["id"]==r["key"]
                        and type(entry["shift"]) is int and entry["shift"]==j and
                        entry["prediction"] in tuple(LETTERS[:width])+("",),"canonical order or letter")
                if j==0:
                    first=pair["original"][i]
                    require(first==entry and type(first["shift"]) is int,"original mismatch")
                cursor+=1


def outcomes(rows,refs,files,circular):
    """Official scores plus independently aligned hit and complete-answer vectors."""
    require(type(circular) is bool,"metric")
    ids={q["id"]:q for q in refs}
    require(len(rows)==len(ids)==len(refs) and set(ids)=={r["key"] for r in rows},"reference identity")
    for r in rows:
        q=ids[r["key"]]
        require(q["family"]==r["family"] and q["n"]==len(r["options"]) and
                q["answer"] in tuple(LETTERS[:q["n"]]),"reference identity or answer")
    hit=np.zeros((len(rows),len(ARMS),len(MODELS)),dtype=bool)
    complete=np.zeros_like(hit)
    official={}
    for m,model in enumerate(MODELS):
        official[model]={}
        for a,arm in enumerate(ARMS):
            seq=files[model][arm]["circular" if circular else "original"]
            result=score(refs,seq,circular)
            families=Counter()
            cursor=0
            for i,r in enumerate(rows):
                q=ids[r["key"]]
                size=q["n"] if circular else 1
                selected=[t["prediction"] for t in seq[cursor:cursor+size]]
                complete[i,a,m]=all(selected)
                hit[i,a,m]=complete[i,a,m] and all(
                    (LETTERS.index(x)+shift)%q["n"]==LETTERS.index(q["answer"])
                    for shift,x in enumerate(selected))
                families[q["family"]]+=int(hit[i,a,m])
                cursor+=size
            require(cursor==len(seq) and result["total"]==len(rows) and
                    result["correct"]==hit[:,a,m].sum() and
                    dict(families)==result["by_family_correct"] and
                    result["by_family_total"]==dict(Counter(q["family"] for q in refs)),
                    "official score mismatch")
            official[model][arm]=result
    return hit,complete,official


def shared(rows,hit,complete):
    """For circular scoring, explicit errors require every shift to be answered."""
    require(hit.shape==complete.shape==(len(rows),len(ARMS),3) and not (hit & ~complete).any(),
            "unanswered hit")
    none=~hit.any(2)
    wrong=none & complete.all(2)
    records={}
    summary={}
    for a,arm in enumerate(ARMS):
        counts=dict(blank_by_model=(~complete[:,a]).sum(0).tolist())
        for label,mask in (("unhit",none[:,a]),("wrong",wrong[:,a])):
            counts[label]=int(mask.sum())
            counts[label+"_images"]=len({r["sha"] for r,b in zip(rows,mask,strict=True) if b})
        summary[arm]=counts
    for r,u,w in zip(rows,none,wrong,strict=True):
        records[r["uid"]]=dict(sha=r["sha"],unhit=[k for k,v in zip(ARMS,u,strict=True) if v],
                                wrong=[k for k,v in zip(ARMS,w,strict=True) if v])
    return summary,records


def paired(hit,groups,reps=REPS):
    """All models and baselines share the same bootstrap draws for each grouping."""
    require(hit.shape==(len(groups),len(ARMS),3) and len(groups)>0 and hit.dtype==np.bool_,"paired data")
    x=hit.astype(int)
    diff=np.stack([x[:,ARMS.index("Full")]-x[:,ARMS.index(a)] for a in CONTRASTS],axis=1)
    ci=bounds(diff,groups,reps)
    raw=np.array([[exact(diff[:,a,m],groups) for m in range(3)] for a in range(len(CONTRASTS))])
    adjusted=np.concatenate([holm(raw[0]),holm(raw[1:].ravel())]).reshape(raw.shape)
    table={}
    for j,k in enumerate(CONTRASTS):
        z=diff[:,j]
        table[k]=dict(gain=(z>0).sum(0).tolist(),harm=(z<0).sum(0).tolist(),
                      net=z.sum(0).tolist(),pp=(z.mean(0)*100).round(4).tolist(),
                      ci95=ci[j] if ci is not None else None,
                      p=raw[j].tolist(),holm=adjusted[j].tolist())
    return dict(units=len(set(groups)),n=len(groups),comparisons=table)


def evaluate(rows,groups,refs,files,reps=REPS):
    """Return report and private shared-error traces. Inputs must cover all models."""
    require(set(files)==set(MODELS) and len(rows)==len(groups),"panel coverage")
    for r,g in zip(rows,groups,strict=True):
        require(g["uid"]==r["uid"] and all(isinstance(g[k],str) and g[k] for k in VIEWS),
                "group alignment")
    for model in MODELS:
        validate(rows,files[model])
    result=dict(models=MODELS,reps=reps,seed=SEED)
    traces={}
    for label,circular in (("original",False),("circular",True)):
        hit,complete,official=outcomes(rows,refs,files,circular)
        if not circular:
            original=hit
        else:
            require(not (hit & ~original).any(),"circular requires shift zero")
        summary,traces[label]=shared(rows,hit,complete)
        by_group={}
        # Equal group counts alone do not imply identical partitions.
        cached={}
        for k in VIEWS:
            ids=tuple(g[k] for g in groups)
            if ids not in cached:
                cached[ids]=paired(hit,ids,reps)
            by_group[k]=cached[ids]
        result[label]=dict(official=official,shared=summary,by_group=by_group)
    return result,traces
