"""Audit MQ180 pair counts from raw margins and recomputed geometry.

python -B scripts/mq180_audit.py KNEES TORSO PANEL RUN SCORED SCORE_PIN NEW_JSON
The historical CPU geometry supplies the reference and original projection order.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from mq81_views import load_data
from mq172_input import loaded
from mq172_audit import reference
from mq180_data import same, require, INPUT, dump, receipt
from mq180_check import load
from mq180_stats import version

NAMES = ("Lin","Q","B","Shift","Both")


def signals(knees,torso,d,aux,fit):
    old = loaded(torso/"input",INPUT)
    k = load_data(knees)
    ref = reference(old)
    for key in ("frame","clip"):
        same(aux[key],old[key])
    s = old["subject"]
    same(d["subject"],s)
    x = np.concatenate((old["x"][:,[6,7,4,5]],k["x"][:,[2,3,0,1]]),axis=1)
    homogeneous = np.concatenate((x,np.ones_like(x[...,:1])),axis=-1)
    uvw = np.einsum("nvkl,npl->nvpk",(old["K"]@old["E"])[s],homogeneous)
    uv = uvw[...,:2]/uvw[...,2:]
    hips = uv[:,:,2:4].mean(-2)
    u = uv[:,:,:2].mean(-2)-hips
    across = uv[:,:,1]-uv[:,:,0]
    length = np.hypot(u[...,0],u[...,1])
    require(np.all((uv>=0)&(uv<[3840,2160])) and np.all(length>=1),"ideal projections")
    centered = (uv-hips[:,:,None,:])/length[:,:,None,None]
    np.testing.assert_allclose(d["features"],centered.reshape(len(s),3,16),rtol=0,atol=1e-9)
    face = -np.linalg.det(np.stack((u,across),axis=-2))
    face[np.hypot(across[...,0],across[...,1])<1.] = 0.

    def classify(x,eps=1e-7):
        return np.where(x>eps,1,np.where(x<-eps,-1,0))
    c,b = ref["c"],ref["hip_b"]
    same(classify(c),classify(d["targets"][:,:,0]))
    same(np.broadcast_to(classify(b)[:,None],c.shape),classify(d["targets"][:,:,1]))
    same(aux["facing"],classify(face,1e-9))
    same(aux["oracle"],classify(ref["shoulder_image"],1e-9))
    h = classify(uv[:,:,7,1]-uv[:,:,6,1],1e-9)
    same(h,aux["height"])
    v = classify(fit["pred"])
    data = {k:(v[:,:,j,0],v[:,:,j,1]) for j,k in enumerate(NAMES)}
    data.update(H=(h,h),F=(v[:,:,1,0],v[:,:,1,0]*aux["facing"]),
                O=(classify(c),classify(c)*aux["oracle"]))
    return c,b,data


def check_test(test,delta):
    signs = 2*((np.arange(8192)[:,None]>>np.arange(13))&1)-1
    mean = delta.mean()
    same(test["patterns"],8192)
    p = np.mean(abs((signs*delta).mean(1))>=abs(mean)-1e-11)
    same(test["p"],p)
    rng = np.random.default_rng(20270102)
    weights = np.array([np.bincount(rng.integers(13,size=13),minlength=13) for _ in range(10000)])
    interval = np.quantile(weights@delta/13,[.025,.975])
    leave = [np.delete(delta,i).mean() for i in range(13)]
    np.testing.assert_allclose(test["interval_pp"],interval,rtol=0,atol=1e-10)
    np.testing.assert_allclose(test["leave_pp"],[min(leave),max(leave)],rtol=0,atol=1e-10)


def audit(knees,torso,panel,run,scored,pin,out):
    data = receipt(scored,pin,version())
    d,aux,fit = load(panel,run,data["parent"])
    c,b,pred = signals(knees,torso,d,aux,fit)
    with np.load(scored/"decisions.npz",allow_pickle=False) as stored:
        for k,(pc,pb) in pred.items():
            same(stored[k],np.stack((pc,pb),axis=2))
    blocks = json.loads((scored/"results.json").read_text())["scopes"]
    num = 0
    for k,item in blocks.items():
        i,j = (0,1) if k.startswith("LM_") else (1,2) if k.startswith("MR_") else (0,2)
        keep = np.minimum.reduce((abs(c[:,i]),abs(c[:,j]),abs(b)))>=(
            1e-7 if k.startswith("any_") or k=="all" else 100.)
        if k.startswith("sparse_"):
            keep &= aux["frame"]%50==0
        if k.endswith(("same","reverse")):
            keep &= (np.sign(c[:,i])!=np.sign(c[:,j]))==k.endswith("reverse")
        idx,ids = np.flatnonzero(keep),d["subject"][keep]
        people,count = np.unique(ids,return_counts=True)
        same([item["n"],item["people"],item["clips"]],
             [len(idx),len(people),len(set(aux["clip"][keep]))])
        result = {}
        for name,(pc,pb) in pred.items():
            record = item["methods"][name]
            A,D = np.sign(c[keep,i])*pc[keep,i],np.sign(c[keep,j])*pc[keep,j]
            E,G = np.sign(b[keep])*pb[keep,i],np.sign(b[keep])*pb[keep,j]
            result[name] = (A+D+E+G==4).astype(int)
            same(record["joint"],sum(result[name]))
            same(record["endpoint"],[[sum(A==1),sum(E==1)],[sum(D==1),sum(G==1)]])
            same(record["both"],[sum(A+D==2),sum(E+G==2)])
            same(record["both_wrong"],[sum(A+D==-2),sum(E+G==-2)])
            same(record["relation"],[sum(A*D==1),sum(E*G==1)])
            same(record["unresolved"],sum(A*D*E*G==0))
        mask = np.sign(c[keep][:,[i,j]])*np.sign(b[keep,None])
        same(item["F_upper"],sum((mask==aux["facing"][keep][:,[i,j]]).all(1)))
        same([row["n"] for row in item["subjects"]],count)
        for name,value in result.items():
            record = item["methods"][name]
            change = value-result["Q"]
            group = np.array([change[ids==person].sum() for person in people])
            pp = group/count*100
            total = np.array([value[ids==person].sum() for person in people])
            same([row["by_method"][name] for row in item["subjects"]],total)
            np.testing.assert_allclose([record["macro_pct"],record["delta_pp"]],
                                       [np.mean(total/count)*100,pp.mean()],atol=1e-10)
            same([record["net"],record["fixed"],record["harmed"]],
                 [sum(change),sum(change==1),sum(change==-1)])
            same(record["people"],[sum(group>0),sum(group==0),sum(group<0)])
            if name=="B":
                same([row["delta"] for row in item["subjects"]],group)
                same(record["B_net_by_C"],[sum(change),record["both"][1]-
                     item["methods"]["Q"]["both"][1]-sum(change)])
                if k=="LR_reverse":
                    check_test(record["test"],pp)
            num += 1
    same(num,96)
    summary = dict(views=int(c.size),axes_decisions=int(2*c.size*len(pred)),scopes=len(blocks),
                   method_blocks=num,permutations=8192,bootstrap=10000)
    dump(out,summary)
    print(summary)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("knees","torso","panel","run","scored","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    audit(**vars(cli.parse_args()))
