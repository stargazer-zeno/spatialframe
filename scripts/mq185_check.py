"""Independent CPU projection and unscored decision lock for MQ185.

python -B scripts/mq185_check.py RUNS RUN PANEL_PIN GPU_PIN NEW_DIR
Inputs contain historical predictions, never their hit masks. Save both panels.
"""
import argparse
from pathlib import Path
import numpy as np
from mq185_data import (versions, sign, receipt, same, parameters, geometry, run, TAGS, PHOTO,
                        BLIND, APPLY, OLD, photo, applied, old_code, require, dump, digest, array)
from mq185_apply import code, HEADS
from mq181_check import restore, reconstruct
from mq184_data import image
from mq77_inputs import load

METHODS = HEADS+("A",)
PAIRS = (("R","D"),("D","C"),("R","C"),("D","A"),("R","A"),("R","S"),
         ("R","F"),("R","Y"),("R","Swap"),("C","A"),("B","C"),("D","B"),("R","B"))


def sources():
    return code()+[digest(Path(__file__))]


def cpu(x,s,params):
    mean,scale,w,offset,beta = params
    raw = reconstruct(x,[mean,scale,w,offset])
    y = image(x)*(s!=0)
    output = []
    for i,coeff in enumerate(beta):
        c = raw[i,:,1,0]
        b = raw[i,:,2,1]
        v = np.column_stack((np.ones(len(x)),(x-mean[i,:16])/scale[i,:16]))
        def adjust(bits,k):
            return np.column_stack((v*bits[:,:1],v*bits[:,1:]))@coeff[k].reshape(-1)
        d = adjust(s,0)
        output.append(np.column_stack((c,b,c+d,c+adjust(s,1),c+d*.6,c+adjust(s,4),
                                       c+adjust(y,2),c+adjust(s[:,::-1],1))))
    return np.stack(output)


def tools(z,ankle,ok,pol):
    require(z.shape==(13,len(ankle),len(HEADS)) and len(pol)==len(ok)==len(ankle),
            "prediction count")
    t = np.column_stack((sign(z.mean(0)),ankle))*pol[:,None]
    t[~ok] = 0
    require(np.isin(t,[-1,0,1]).all(),"direction domain")
    return t


def differences(answer,votes,groups):
    stats = {}
    for left,right in PAIRS:
        i,j = METHODS.index(left),METHODS.index(right)
        gap = answer[:,i]!=answer[:,j]
        stats[left+"-"+right] = dict(changed=gap.sum(0).tolist(),
             changed_groups=len(set(groups[gap[:,0]])),
             maximum_pp=(100*gap.mean(0)).tolist(),
             common=int(((votes[:,i]!=0)&(votes[:,j]!=0)).sum()))
    return stats


def validate(source,folder,pin,gpu,out):
    receipt(folder/"panel",pin,versions())
    require(receipt(folder/"apply",gpu,code())["parent"]==pin,"input")
    same(load(folder/"apply/config.json")["heads"],HEADS)
    prev = run(source,"181_transfer")
    receipt(prev/"panel",PHOTO,photo())
    receipt(prev/"apply",APPLY,applied())
    receipt(prev/"blind",BLIND,old_code())
    ledger,stable = geometry(source)
    s = stable[:,:2]
    x = np.load(prev/"panel/features.npy",allow_pickle=False)
    packed = array(folder/"panel/features.npz")
    same(x,packed["x"])
    same(s,packed["s"])
    calc = cpu(x,s,parameters(source))
    z = array(folder/"apply/margins.npz")
    past = array(prev/"apply/margins.npz")["batch"]
    gaps = {}
    require(set(z)=={"single","batch"},"two paths")
    for key,a in z.items():
        np.testing.assert_allclose(calc,a,atol=1e-9,rtol=1e-11)
        same(sign(calc),sign(a))
        same(sign(calc.mean(0)),sign(a.mean(0)))
        np.testing.assert_allclose(a[:,:,:2],np.stack((past[:,:,1,0],past[:,:,2,1]),2),
                                   atol=1e-9,rtol=1e-11)
        ix = (s==0).all(1)
        same(a[:,ix,2:],np.repeat(a[:,ix,:1],6,axis=2))
        gaps[key] = float(abs(calc-a).max())
    result = dict(fold_margins=int(calc.size),cpu_gap_mm=gaps,methods=METHODS,
                  work=load(folder/"apply/work.json"),panels={})
    out.mkdir()
    for q,tag in enumerate(TAGS):
        selected = ledger["q"]==q
        d,a = [array(prev/u/(tag+".npz")) for u in ("panel","blind")]
        ix = d["main"]
        same(d["sha"][ix],ledger["sha"][selected])
        same(d["sha"],a["sha"])
        same(d["ids"],a["ids"])
        def act(margins):
            return tools(margins[:,selected],stable[selected,2],d["ok"],d["pol"])
        t = act(z["batch"])
        same(t,act(calc))
        same(t,act(z["single"]))
        ans = restore(d["votes"],ix,t)
        for head,old in (("C","C"),("B","B"),("A","AnkleC")):
            i,j = METHODS.index(head),OLD.index(old)
            same(t[:,i],a["tools"][:,j])
            same(ans[:,i],a["answer"][:,j])
        g = d["group"][ix]
        samples = {"eligible":np.ones(len(g),bool)}
        if q:
            samples["unlinked"] = d["unlinked"]
        block = {key:differences(ans[ix[m]],t[m],g[m]) for key,m in samples.items()}
        result["panels"][tag] = block
        print(tag,[(k,item["R-D"]["changed"],item["R-C"]["changed"],item["D-C"]["changed"])
                   for k,item in block.items()])
        np.savez(out/(tag+".npz"),ids=d["ids"],sha=d["sha"],tools=t,answer=ans)
    dump(out/"recount.json",result)
    dump(out/"seal.json",dict(panel=pin,gpu=gpu,code=sources(),
                              files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(gaps)
    print("blind",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key,t in (("source",Path),("folder",Path),("pin",str),("gpu",str),("out",Path)):
        p.add_argument(key,type=t)
    validate(**vars(p.parse_args()))
