"""Independent scalar checks for all MQ207 comparisons.

python -B scripts/mq207_audit.py RUN SCORE_PIN MQ180 MQ206 NEW_JSON
Use original camera targets, sealed scores and integer event counts.
"""
from pathlib import Path
import sys
import numpy as np
from mq205_audit import inference
from mq206_audit import subsets,check_pair,vote
from mq207_score import code,json_at,reference,trained
from mq207_fit import CROSS,same,receipt,require,table,dump

NAMES = ("base","derivative","smooth","shift","augment")


def audit(run,pin,old,cameras,path):
    bp = receipt(run/"scored",pin,code())["parent"]
    require(receipt(run/"fit2",bp,trained())["parent"]==CROSS,"lock")
    f = table(run/"fit2/fitted.npz")
    e = table(run/"scored/evaluation.npz")
    r = json_at(run/"scored/results.json")
    before,_,x = reference(old,cameras)
    for key in ("y","body","flags","heights","rid","same","other","reverse"):
        same(e[key],before[key])
    with np.load(old/"panel/fit.npz",allow_pickle=False) as src:
        t = src["targets"][e["rid"]][:,[0,2]]
    y = e["y"][:,:,1]
    z = np.empty((3,2,5,130,2),int)
    for i in range(130):
        for v in (0,1):
            idx = 2*i+v
            a = x[idx]
            p = list(a)+[a[j]*a[l] for j in range(16) for l in range(j,16)]+[1.]
            for src in (0,1):
                raw = p@f["params"][i//10,src]
                np.testing.assert_allclose(e["projected"][:,src,idx],raw,atol=1e-7,rtol=1e-10)
                for k in range(3):
                    values = raw if k==2 else f["raw"][:,src,k,idx]
                    valid = k==2 or f["valid"][k,idx]
                    z[k,src^v,:,i,v] = [vote(val) if valid else 0 for val in values]
    same(e["z"],z)
    nsets = 0
    for k,key in enumerate(("center","largest","projection")):
        b = ((e["body"][k]==e["y"][:,:,0])&(e["body"][k]!=0)).all(1)
        groups = subsets(k,t,e)
        rev = [i for i,(a,c) in enumerate(y) if a*c<0]
        fixed = [i for i in rev if e["heights"][k,2*i]*e["heights"][k,2*i+1]>0]
        groups.update(any_reverse=rev,height_fixed_reverse=fixed,
                      strong_fixed=[i for i in fixed if i in groups["reverse"]])
        for j,s in enumerate(("same","other")):
            v = z[k,j]
            u = r[key][s]
            for name,ids in groups.items():
                q = u["sets"][name]
                same(q["n"],len(ids))
                for m,label in enumerate(NAMES):
                    counts = q["methods"][label]
                    h = [[bool(v[m,i,l] and v[m,i,l]==y[i,l]) for l in (0,1)] for i in ids]
                    same([counts[x] for x in ("left","right","both","four","missing","flipped")],
                         [sum(a[0] for a in h),sum(a[1] for a in h),sum(map(all,h)),
                          sum(all(a) and b[i] for i,a in zip(ids,h,strict=True)),
                          int((v[m,ids]==0).sum()),sum(v[m,i,0]*v[m,i,1]<0 for i in ids)])
                require(q["change"]==check_pair(ids,v[1],v[0],y,b),"effects")
                nsets += 1
            ok = ((v==y)&(v!=0)).all(2)
            same(u["person"],ok.reshape(5,13,10).sum(2).T)
            for m,label in enumerate(NAMES):
                if m!=1:
                    inference((ok[1].astype(int)-ok[m]).tolist(),u["tests"][label])
            inference(((ok[1].astype(int)-ok[0])*b).tolist(),u["joint"])
    require(r["primary"]==r["center"]["other"]["tests"]["base"],"primary")
    info = dict(routed_views=int(e["z"].size),sets=nsets,method_counts=nsets*5,
                checks_on_intervals=30,discrepancies=0)
    dump(path,info)
    print(info)


if __name__=="__main__":
    run,pin,old,cameras,out = sys.argv[1:]
    audit(Path(run),pin,Path(old),Path(cameras),Path(out))
