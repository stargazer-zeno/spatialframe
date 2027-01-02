"""Reconstruct video reference orders and correction decisions independently.

python -B scripts/mq188_audit.py RUNS SCORE_DIR SCORE_PIN NEW_JSON
Rebuild margins from archived amplitudes and verify counts, gains and grouping per person.
"""
import argparse
from pathlib import Path
import numpy as np
from mq81_views import load_data
from mq172_input import loaded
from mq184_fit import code as fit
from mq185_data import WEIGHTS
from mq180_data import sign
from mq188_capture import ORDERS
from mq188_data import INPUT, run, array, same, receipt, write, require
from mq188_media import json_at
from mq188_score import NAMES, code


def verify(root,folder,pin,out):
    receipt(folder,pin,code())
    result = json_at(folder/"results.json")
    same(result["methods"],NAMES)
    s = array(folder/"decisions.npz")
    trained = run(root,"184_noise")/"fit"
    receipt(trained,WEIGHTS,fit())
    prior = array(trained/"learned.npz")
    legs = load_data(run(root,"81_views")/"data")
    trunk = loaded(run(root,"172_axis")/"input",INPUT)
    times = np.flatnonzero(np.isin(legs["clip"],ORDERS[result["phase"]])&(legs["frame"]%50==0))
    who = legs["subject"][times]
    same(s["rows"],times)
    same(s["person"],who)
    pred,local,depth,body,axes = [],[],[],[],[]
    max_error = 0.
    for r,j in zip(times,who,strict=True):
        p,q = trunk["x"][r],legs["x"][r]
        v = np.cross(p[3]-p[2],p[5]-p[4])
        v /= np.linalg.norm(v)
        fore = v@(q[1]-q[0])
        for cam in (0,2):
            idx = len(local)
            e = legs["E"][j,cam,2]
            z = q@e[:3]+e[3]
            truth = sign(z[:2]-z[2:])
            local.append(truth)
            delta = z[0]-z[1]
            depth.append(delta)
            body.append(fore)
            raw,mirror = s["signs"][idx,0]
            stable = np.where(raw*mirror==1,mirror,0)
            same(stable,s["stable"][idx,0])
            obs = stable[:2]
            # For a positive optical depth the vertical pixel difference preserves the sign.
            uv = (legs["K"][j,cam]@(legs["E"][j,cam,:,:3]@q.T+legs["E"][j,cam,:,3:4]))
            y = uv[1]/uv[2]
            y = np.sign(y[:2]-y[2:])*(obs!=0)
            c,b = prior["base"][r,cam]
            amp = prior["amplitude"][r,cam]
            margins = np.asarray([c,b,c+obs@amp[0],c+obs@amp[1],c+.6*(obs@amp[0]),
                                  c+obs@amp[4],c+y@amp[2],c+obs[::-1]@amp[1]])
            max_error = max(max_error,float(abs(margins-s["margin"][idx]).max()))
            f = sign(margins)
            axes.append(f[1])
            pred.append([f[0],*f[2:],stable[2],sign(c+raw[:2]@amp[0]),
                         sign(c+(truth*(obs!=0))@amp[0]),sign(c+truth@amp[0]),raw[2]])
    require(max_error<1e-8,"margin reconstruction")
    pred = np.asarray(pred).reshape(-1,2,len(NAMES))
    a,b = [np.asarray(v).reshape(-1,2) for v in (depth,body)]
    c = sign(a)
    same(c,s["c"])
    same(sign(b),s["b"])
    same(pred,s["pred"])
    same(np.asarray(local),s["truth"])
    same(np.asarray(axes).reshape(-1,2),s["body"])
    strong = (abs(a)>=100).all(1)&(abs(b)>=100).all(1)
    rev = np.prod(c,axis=1)<0
    same(strong&rev,s["reverse"])
    same(strong&~rev,s["same"])
    subsets = 0
    for k,mask in (("all",np.ones(len(times),bool)),("same",strong&~rev),("reverse",strong&rev)):
        r = result[k]
        for j in [None,*np.unique(who)]:
            idx = set(np.flatnonzero(mask if j is None else mask&(who==j)))
            t = r["pooled"] if j is None else r["per_person"][str(j)]
            body_ok = {i for i in idx if all(s["body"][i]==s["b"][i])}
            same([t["times"],t["body_both"]],[len(idx),len(body_ok)])
            ok,on = [],[]
            for h in range(len(NAMES)):
                ok.append({i for i in idx if all(pred[i,:,h]==c[i])})
                on.append({i for i in idx if all(pred[i,:,h]!=0)})
                single = sum(int(pred[i,v,h]==c[i,v]) for i in idx for v in (0,1))
                same([t[name][h] for name in ("available","single","both","joint","gain","loss")],
                     [len(on[h]),single,len(ok[h]),len(ok[h]&body_ok),len(ok[h]-ok[0]),len(ok[0]-ok[h])])
            if j is not None:
                for label,l,h in (("D-C",1,0),("D-A",1,7),("R-D",2,1),("R-S",2,3),("D-A_common",1,7)):
                    den = on[l]&on[h] if label=="D-A_common" else idx
                    left,right = ok[l]&den,ok[h]&den
                    same(t[label],[len(den),len(left),len(right),len(left-right),len(right-left)])
            subsets += 1
        for name in ("all","omit_first"):
            for label,summary in r[name]["comparisons"].items():
                rows = [item[label] for j,item in r["per_person"].items()
                        if (name=="all" or int(j)!=0) and item[label][0]]
                same([summary["people"],summary["times"]],[len(rows),sum(t[0] for t in rows)])
                if rows:
                    x = np.mean([(v[1]-v[2])/v[0] for v in rows])*100
                    require(abs(x-summary["macro_pp"])<1e-10,"macro contrast")
                else:
                    require(summary["macro_pp"] is None,"empty contrast")
    z = dict(times=len(times),person_groups=subsets,reference_signs=len(local)*2,
             target_orders=len(depth)*2,predictions=int(pred.size),peak_margin_gap_mm=max_error,
             discrepancies=0)
    write(out,z)
    print(z)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","folder","pin","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    verify(**vars(p.parse_args()))
