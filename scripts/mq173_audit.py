"""Independently recompute MQ173 raster signs and audit the paired report.

python -B scripts/mq173_audit.py RUN BLIND_PIN NEW_JSON [--score SCORE_PIN]
Runs before scoring and again with frozen correctness masks. No QA label reads.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest,dump
from mq77_inputs import load,seal
from mq77_policy import require
from mq150_data import same,array
from mq173_geometry import METHODS
from mq173_readout import frozen
from mq173_roster import panel


def direction(m,eps=1e-12):
    return 0 if m is None or abs(m)<=eps else 1 if m>0 else -1


def independent(depth,f,flip,points,pose,old):
    """Sample original pixel indices in both rasters and evaluate determinants."""
    height,width=depth.shape
    radius=max(1,int(np.rint(min(width,height)*.01)))
    def measure(uv):
        i,j=np.minimum(np.rint(uv).astype(int),[width-1,height-1])
        xx=np.arange(max(i-radius,0),min(i+radius+1,width))
        if flip:
            xx=width-1-xx
        yy=np.arange(max(j-radius,0),min(j+radius+1,height))
        d=float(np.median(depth[np.ix_(yy,xx)]))
        return d if .0001<d<10000 else None
    a,b=[measure(p) for p in points]
    c=direction(None if None in (a,b) else a-b)
    previous=direction(old)
    image=face=body=0
    s=None
    valid=np.isfinite(pose).all() and (pose[:,2]>=.5).all() and (pose[:,:2]>=0).all()
    if valid and (pose[:,:2]<[width,height]).all():
        joint=pose[:,:2]
        up=(joint[:2]-joint[2:]).mean(0)
        across=joint[1]-joint[0]
        if np.hypot(*up)>=1 and np.hypot(*across)>=1:
            image=direction(np.linalg.det([across,up]),1e-9)
        camera=np.array([[f,0,(width-1)*.5],[0,f,(height-1)*.5],[0,0,1]])
        def ray(p,d):
            return np.linalg.solve(camera,np.append(p,1.)*d)
        zs=[measure(p) for p in joint]
        if None not in zs:
            j=np.array([ray(p,d) for p,d in zip(joint,zs)])
            u=(j[:2]-j[2:]).mean(0)
            w=j[1]-j[0]
            l,r=np.linalg.norm(u),np.linalg.norm(w)
            area=np.sqrt(max(0.,np.linalg.det(np.stack([u,w])@np.stack([u,w]).T)))
            if min(l,r)>1e-9 and area>=.1*l*r:
                s=np.linalg.det([u,w,[0,0,-1]])/area
                face=direction(s,1e-9)
                if None not in (a,b):
                    diff=ray(points[1],b)-ray(points[0],a)
                    body=direction(np.linalg.det([u,w,diff])/area)
    kind="missing" if s is None else "front" if s>=.5 else "back" if s<=-.5 else "side"
    return [previous,previous*image,c,c*image,c*face,body],kind


def check_rasters(root,pin,x):
    record=load(root/"blind/seal.json",pin)
    p=panel(root/"panel",record["panel"])
    for k in p:
        same(x[k],p[k])
    n=0
    for name in ("pilot","rest"):
        files=seal(root/name,record[name])["files"]
        for filename in sorted(files):
            if not filename.endswith(".npz"):
                continue
            i=int(Path(filename).stem)
            require(i==n,"non-consecutive shard")
            d=array(root/name/filename)
            signs,kinds=zip(*(independent(d["depth"][j],d["f"][j],j,x["xy"][i],
                                           x["joints"][i],x["old"][i,j]) for j in range(2)))
            same(signs,x["screen"][i])
            category=kinds[0] if kinds[0]==kinds[1] else "missing" if "missing" in kinds else "mixed"
            require(x["bins"][i]==category,"facing bin")
            for m,(a,b) in enumerate(zip(*signs)):
                vote=(a if a==b else 0)*int(x["h"][i])*int(x["pol"][i])
                require(vote==x["tools"][i,m],"side or polarity")
                same(x["answer"][i,m],[vote]*3 if vote else x["fallback"][i])
            n+=1
    require(n==67,"complete requests")
    same(x["answer"][:,0],x["votes"])
    return dict(images=n,resampled_views=n*2,screen_signs=n*2*len(METHODS),
                signed_votes=n*len(METHODS),final_predictions=n*len(METHODS)*3)


def check_report(root,pin,score,x):
    path=root/"scored"
    m=seal(path,score)
    require(m["blind"]==pin and m["code"]==digest(Path(__file__).with_name("mq173_score.py"))
            and m["stats"]==digest(Path(__file__).with_name("mq173_stats.py")),"score provenance")
    h=array(path/"hits.npz")
    y=load(path/"results.json")
    hit=h["hit"]
    base=hit[:,0]
    scopes=dict(all=np.ones(67,bool),one=x["people"]==1,multiple=x["people"]>1,
                accepted=x["accepted"],prior_fallback=~x["accepted"],
                torso=x["torso"],no_torso=~x["torso"])
    for k in ("category","part","bins"):
        scopes.update({v:x[k]==v for v in np.unique(x[k])})
    tests=0
    for key,sec in y["sections"].items():
        rows=np.flatnonzero(scopes.get(key,np.zeros(67,bool)))
        require(len(rows)==sec["n"] and sec["groups"]==len(set(x["group"][rows])),"group")
        all_hits={k:hit[:,j] for j,k in enumerate(METHODS)}
        all_hits.update(direct=h["direct"],markers=h["fallback"])
        for k,t in all_hits.items():
            v=sec["methods"][k]
            a,b=t[rows],base[rows]
            delta=a.astype(int)-b.astype(int)
            same(v["correct"],a.sum(0))
            same(v["vs_full"]["fixed"],(delta>0).sum(0))
            same(v["vs_full"]["lost"],(delta<0).sum(0))
            same(v["vs_full"]["net"],delta.sum(0))
            if key=="all":
                same(y["correct609"][k],np.array([483,488,476])+delta.sum(0))
            if k in METHODS:
                j=METHODS.index(k)
                covered=x["tools"][rows,j]!=0
                same(v["covered"],covered.sum())
                same(v["correct_tool"],a[covered,0].sum())
                same(v["wrong_tool"],(~a[covered,0]).sum())
                same(a[~covered],h["fallback"][rows[~covered]])
            tests+=1
        for name,v in sec["contrasts"].items():
            first,second=name.split("_vs_")
            i,j=METHODS.index(first),METHODS.index(second)
            use=rows[(x["tools"][rows,i]*x["tools"][rows,j])!=0]
            d=hit[use,i,0].astype(int)-hit[use,j,0].astype(int)
            same([v["common"],v["joint_gain"],v["joint_loss"],v["opposite"]],
                 [len(use),(d>0).sum(),(d<0).sum(),np.count_nonzero(d)])
            same(v["net"],hit[rows,i].sum(0)-hit[rows,j].sum(0))
    delta=hit[:,-1].astype(int)-hit[:,3].astype(int)
    groups=sorted(set(x["group"]))
    g=len(groups)
    draws=np.random.default_rng(20270102).integers(g,size=(10000,g))
    w=np.stack([np.bincount(row,minlength=g) for row in draws])
    item=w[:,np.searchsorted(groups,x["group"])]
    q=(item@delta)/item.sum(1)[:,None]
    np.testing.assert_allclose(y["bootstrap"]["body_minus_image_pp"],
                               np.percentile(q,[2.5,97.5],axis=0).T*100,atol=1e-10)
    return dict(method_sections=tests,paired_sections=sum(len(v["contrasts"])
                for v in y["sections"].values()),bootstrap_replayed=len(q))


def audit(root,pin,out,score):
    x=frozen(root/"blind",pin)
    result=check_rasters(root,pin,x)
    if score is not None:
        result.update(check_report(root,pin,score,x))
    dump(out,result)
    print(result,digest(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    p.add_argument("--score")
    audit(**vars(p.parse_args()))
