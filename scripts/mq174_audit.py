"""Recount MQ174 decisions from maps and optionally audit sealed hit masks.

python -B scripts/mq174_audit.py RUN PIN NEW_JSON [--score SCORE_PIN]
Compute geometric signs via linear solves, verify arm assignments, compare
paired gains, exact probabilities and cluster intervals. No QA references.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest,dump
from mq77_inputs import seal,load
from mq77_policy import require
from mq150_data import same,array
from mq173_audit import independent
from mq174_roster import panel
from mq174_readout import frozen

ORDER="HCIBRS"


def check_pixels(root,pin,x):
    record=load(root/"blind/seal.json",pin)
    p=panel(root/"panel",record["panel"])
    for k,v in p.items():
        same(v,x[k])
    base=x["votes"]
    expected=np.stack([base]*len(ORDER),axis=1)
    for name,ids in (("pilot",range(2)),("rest",range(2,18))):
        files=seal(root/name,record[name])["files"]
        for i in ids:
            key=f"{i:03}.npz"
            require(key in files,"frame not sealed")
            d=array(root/name/key)
            row=x["main"][i]
            pts=x["xy"][i]
            h,pol=int(x["mapping"][row]),int(x["pol"][row])
            low=1 if pts[1,1]>pts[0,1] else -1
            step=x["category"][row]=="step"
            for j in range(2):
                signals,_=independent(d["depth"][j],d["f"][j],j,pts,x["joints"][i],0)
                c,img,b=signals[2],signals[3],signals[5]
                same([low,c,img,b,b if step else c,c if step else b],x["screen"][i,j])
            for col,s in enumerate(x["screen"][i].T):
                vote=int(s[0])*pol*h if s[0]*s[1]>0 else 0
                same(vote,x["tools"][i,col])
                if vote:
                    expected[row,col]=vote
    same(expected,x["answer"])
    same(expected[:,0],base)
    same(np.sort(expected[:,:,0][:,4:6],axis=1),np.sort(expected[:,:,0][:,[1,3]],axis=1))
    return dict(views=36,arm_signs=216,merged_votes=108,retained_rows=43,
                final_answers=int(expected.size))


def probability(values):
    mass={0:1}
    for n in values:
        new=Counter()
        for total,count in mass.items():
            new[total+n]+=count
            new[total-n]+=count
        mass=new
    return sum(v for k,v in mass.items() if abs(k)>=abs(sum(values)))/2**len(values)


def check_stats(root,pin,x,score):
    folder=root/"scored"
    meta=seal(folder,score)
    require(meta["blind"]==pin and meta["code"]==digest(Path(__file__).with_name("mq174_score.py"))
            and meta["stats"]==digest(Path(__file__).with_name("mq174_stats.py")),"score provenance")
    result=load(folder/"results.json")
    hit=np.load(folder/"hits.npy",allow_pickle=False)
    for k,v in result["all61"].items():
        a=hit[:,ORDER.index(k)]
        same(a.sum(0),v["correct"])
        same(a.sum(0)-hit[:,0].sum(0)+[483,488,476],v["correct609"])
        same(sum(~a.any(1)),v["missed_by_all"])
    ix=x["main"]
    groups=x["group"][ix]
    unique=sorted(set(groups))
    weights=np.random.default_rng(20270102).integers(len(unique),size=(10000,len(unique)))
    repeated=np.stack([np.bincount(w,minlength=len(unique)) for w in weights])
    counts=repeated[:,np.searchsorted(unique,groups)]
    active=x["tools"]!=0
    kinds=x["category"][ix]
    link=x["shared"][ix]
    good=hit[ix,:,0]
    masks=dict(main=np.ones(len(ix),bool),step=kinds=="step",board=kinds=="board",
               unlinked=~link,linked=link,unlinked_step=(kinds=="step")&~link,
               unlinked_board=(kinds=="board")&~link,common=active[:,1]&active[:,3],
               all_tools=np.logical_and.reduce(active,axis=1))
    for k,mask in masks.items():
        s=result["sections"][k]
        same(s["n"],sum(mask))
        for j,arm in enumerate(ORDER):
            m=s["methods"][arm]
            same([m["correct"],m["correct_tool"],m["wrong_tool"]],
                 [sum(good[mask,j]),sum(good[mask&active[:,j],j]),sum(~good[mask&active[:,j],j])])
        for pair,v in s["pairs"].items():
            a,b=map(ORDER.index,pair)
            d=good[:,a].astype(int)-good[:,b].astype(int)
            eligible=mask&active[:,a]&active[:,b]
            same([v[t] for t in ("fix","harm","net","joint_fix","joint_harm","common")],
                 [sum(d[mask]>0),sum(d[mask]<0),sum(d[mask]),sum(d[eligible]>0),
                  sum(d[eligible]<0),sum(eligible)])
            if k=="main":
                totals=[int(sum(d[groups==i])) for i in unique]
                same(v["p"],probability(totals))
                ci=np.quantile((counts@d)/counts.sum(1),[.025,.975])*100
                np.testing.assert_allclose(ci,v["ci95_pp"],atol=1e-9)
    return dict(method_sections=len(masks)*len(ORDER),contrast_sections=len(masks)*len(s["pairs"]),
                grouped_pairs=len(s["pairs"]),resamples=10000)


def audit(root,pin,out,score):
    x=frozen(root/"blind",pin)
    result=check_pixels(root,pin,x)
    if score is not None:
        result.update(check_stats(root,pin,x,score))
    dump(out,result)
    print(result,digest(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    p.add_argument("--score")
    audit(**vars(p.parse_args()))
