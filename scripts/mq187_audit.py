"""Recount MQ187 from camera calibration, raw depth signs and archived held amplitudes.

python -B scripts/mq187_audit.py RUNS RUN BLIND_PIN SCORE_PIN NEW_JSON
Check the reference axes, all paired counts and the split between missing and wrong.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq81_views import load_data
from mq172_input import loaded
from mq184_fit import code as fit
from mq187_data import ORDER, INPUT, run, array, require, dump, same, receipt, versions
from mq187_capture import code as captured
from mq187_check import sources, WEIGHTS, sign
from mq187_stats import NAMES, code


def ratios(row,obs,ref):
    a = [int(x==y) for x,y in zip(obs.flat,ref.flat,strict=True)]
    bad = sum(1 for x,y in zip(obs.flat,ref.flat,strict=True) if x and x!=y)
    same([len(a),sum(a)+bad,sum(a),bad,len(a)-sum(a)-bad],
         [row[k] for k in ("total","available","correct","wrong","missing")])


def recount(root,folder,blind,pin,out):
    audit = receipt(folder/"scored",pin,code())
    require(audit["parent"]==blind,"score parent")
    info = receipt(folder/"blind",blind,sources())
    receipt(folder/"panel",info["panel"],versions())
    require(receipt(folder/"capture",info["capture"],captured())["parent"]==info["panel"],"capture parent")
    report = json.loads((folder/"scored/results.json").read_bytes())
    same(report["methods"],NAMES)
    recorded = array(folder/"scored/trace.npz")
    locked = array(folder/"blind/locked.npz")
    qb = array(folder/"panel/points.npz")["uv"]
    depth = array(folder/"capture/trace.npz")
    trained = run(root,"184_noise")/"fit"
    receipt(trained,WEIGHTS,fit())
    prior = array(trained/"learned.npz")
    legs = load_data(run(root,"81_views")/"data")
    trunk = loaded(run(root,"172_axis")/"input",INPUT)
    times = np.flatnonzero(np.isin(legs["clip"],ORDER)&(legs["frame"]%50==0))
    same(len(times),56)
    same(locked["rows"],times)
    local,targets,fore,preds,distances = [],[],[],[],[]
    peak = 0.
    for r in times:
        p = trunk["x"][r]
        q = legs["x"][r]
        forward = np.cross(p[3]-p[2],p[5]-p[4])
        forward /= np.linalg.norm(forward)
        body = forward@(q[1]-q[0])
        for cam in (0,2):
            idx = len(local)
            e = legs["E"][0,cam,2]
            z = q@e[:3]+e[3]
            truth = sign(z[:2]-z[2:])
            local.append(truth)
            delta = z[0]-z[1]
            distances.append([delta,body])
            targets.append(int(sign(delta)))
            fore.append(int(sign(body)))
            raw,mirror = depth["signs"][idx,0]
            stable = np.where(raw*mirror==1,mirror,0)
            s = stable[:2]
            y = np.sign(qb[idx,6:8,1]-qb[idx,4:6,1])*(s!=0)
            c,b = prior["base"][r,cam]
            amp = prior["amplitude"][r,cam]
            row = [c,b,c+s@amp[0],c+s@amp[1],c+.6*(s@amp[0]),c+s@amp[4],c+y@amp[2],c+s[::-1]@amp[1]]
            np.testing.assert_allclose(row,locked["margin"][idx],atol=1e-8,rtol=0)
            peak = max(peak,float(abs(row-locked["margin"][idx]).max()))
            v = sign(np.array(row))
            same(v[1],recorded["body"].flat[idx])
            preds.append([v[0],*v[2:],stable[2],sign(c+raw[:2]@amp[0]),
                          sign(c+(truth*(s!=0))@amp[0]),sign(c+truth@amp[0]),raw[2]])
    pred = np.array(preds).reshape(-1,2,len(NAMES))
    target,fore = [np.array(v).reshape(-1,2) for v in (targets,fore)]
    truth = np.array(local)
    same(recorded["truth"],truth)
    same(recorded["pred"],pred)
    same(recorded["b"],fore)
    same(recorded["c"],target)
    ratios(report["body"],recorded["body"],fore)
    obs = depth["stable"][:,0,:2]
    same(locked["bits"],obs)
    for name,s in (("left_leg",np.s_[:,0]),("right_leg",np.s_[:,1]),
                   ("left_view",np.s_[::2]),("right_view",np.s_[1::2]),("stable",np.s_[:])):
        ratios(report["channels"][name],obs[s],truth[s])
    for name,s in (("direct",depth["stable"][:,0,2]),("raw_direct",depth["signs"][:,0,0,2])):
        ratios(report["channels"][name],s,target)
    ratios(report["channels"]["original"],depth["signs"][:,0,0,:2],truth)
    same(report["stable_both"],int(np.prod(abs(obs),1).sum()))
    same(report["stable_both_correct"],int(np.prod(obs==truth,1).sum()))
    xy = np.rint(qb[:,4:8])
    overlap = np.stack([(abs(xy[:,i]-xy[:,j])<=44).all(1) for i,j in ((0,2),(1,3),(2,3),(0,1))],1)
    same(overlap,recorded["overlap"])
    same(overlap.sum(0),report["window_overlap"])
    strong = (abs(np.array(distances)).reshape(-1,4)>=100).all(1)
    rev = np.prod(target,1)<0
    for key,mask in (("all",np.ones(len(times),bool)),("reverse",strong&rev),("same",strong&~rev)):
        indices = set(np.flatnonzero(mask))
        ref = {i for i in indices if all(recorded["body"][i]==fore[i])}
        summary = report["group"][key]
        same([summary["times"],summary["body_both"]],[len(indices),len(ref)])
        for j in range(len(NAMES)):
            ok = {i for i in indices if all(pred[i,:,j]==target[i])}
            on = {i for i in indices if 0 not in pred[i,:,j]}
            singles = sum(int(pred[i,k,j]==target[i,k]) for i in indices for k in range(2))
            if j==0:
                correct,base = ok,on
            same([summary[k][j] for k in ("available","single","both","joint","gain","loss",
                                           "common","common_C","common_method")],
                 [len(on),singles,len(ok),len(ok&ref),len(ok-correct),len(correct-ok),
                  len(base&on),len(correct&on),len(ok&base)])
        for i in ORDER:
            part = {r for r in indices if legs["clip"][times[r]]==i}
            saved = report["per_clip"][str(i)][key]
            same(saved["times"],len(part))
            wins = [{r for r in indices if all(pred[r,:,j]==target[r])} for j in range(len(NAMES))]
            same(saved["both"],[len(w&part) for w in wins])
            same(saved["gain"],[len((w-wins[0])&part) for w in wins])
            same(saved["loss"],[len((wins[0]-w)&part) for w in wins])
            omit = report["omit_one"][str(i)][key]
            same([omit["times"],omit["net"]],[len(indices-part),len(wins[1]-part)-len(wins[0]-part)])
    raw = depth["signs"][:,:,0,:2]
    mirror = depth["signs"][:,:,1,:2]
    stable = np.where(raw*mirror==1,raw,0)
    same(stable,locked["windows"][:,:,:2])
    common = np.all(stable!=0,axis=(1,2))
    same(int(common.sum()),report["coupled"]["common"])
    for j,name in enumerate(("main","half")):
        table = report["coupled"][name]
        s = stable[:,j]
        orig = raw[:,j]
        ratios(table["measured"],s,truth)
        ratios(table["original"],orig,truth)
        same([table["filtered_correct"],table["filtered_wrong"],table["original_missing"]],
             [int(((orig==truth)&(s==0)).sum()),int(((orig==-truth)&(s==0)).sum()),int((orig==0).sum())])
        sets = dict(total=list(range(len(xy))),common=list(np.flatnonzero(common)))
        sets.update({k:[] for k in table["strata"]})
        for i,pts in enumerate(xy):
            hit = min(max(abs(pts[0]-pts[1])),max(abs(pts[2]-pts[3])))<=(44,22)[j]
            k = ("left","right")[i%2]+("_overlap" if hit else "_separate")
            sets[k].append(i)
        expectation = 0
        for key,ids in sets.items():
            row = table[key] if key in table else table["strata"][key]
            ix = {r for r in ids if 0 not in s[r]}
            l,r = [{i for i in ix if s[i,x]!=truth[i,x]} for x in (0,1)]
            opp = {i for i in ix if truth[i,0]!=truth[i,1]}
            same([row[k] for k in ("views","stable","correct","left_only","right_only",
                                    "double","opposite","collapsed")],
                 [len(ids),len(ix),len(ix-l-r),len(l-r),len(r-l),len(l&r),len(opp),len(opp&(l^r))])
            expected = len(l)*len(r)/len(ix) if ix else None
            require(row["expected"]==expected,"independent expected")
            if key in table["strata"] and ix:
                expectation += expected
        require(table["conditional_expected"]==(expectation if table["total"]["stable"] else None),
                "conditional expected")
    check = dict(clips=len(ORDER),coupled_tables=12,reference_bits=truth.size,reference_orders=int(target.size*2),methods=len(NAMES),
        held_gap_mm=peak,groups=len(report["group"]),camera_decisions=int(pred.size),disagreements=0)
    check["changes_vs_C"] = {k:int(np.count_nonzero(pred[:,:,j]!=pred[:,:,0]))
                             for j,k in enumerate(NAMES)}
    for label,val in (("body",1),("left_camera",0),("right_camera",0)):
        x = abs(np.array(distances)[:,val])
        if label!="body":
            x = x[int(label=="right_camera")::2]
        check[label+"_range_mm"] = [float(x.min()),float(x.max())]
    check["stable_double_errors"] = int((obs==-truth).all(1).sum())
    check["equal_leg_signs"] = int((obs[:,0]*obs[:,1]==1).sum())
    check["opposite_reference"] = int((truth[:,0]!=truth[:,1]).sum())
    dump(out,check)
    print(check)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k,t in (("root",Path),("folder",Path),("blind",str),("pin",str),("out",Path)):
        p.add_argument(k,type=t)
    recount(**vars(p.parse_args()))
