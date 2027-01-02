"""Score only sealed per-clip predictions from the held-person table.

python -B scripts/mq188_score.py RUN PANEL_PIN BANK_PIN LOCKS PHASE LOCK_PIN NEW_DIR
Outputs aggregate results, supporting sign arrays, and receipts.
"""
import argparse
import numpy as np
from mq180_data import sign
from mq186_stats import NAMES
from mq188_data import (read_panel, TRAIN, train, run as history, receipt, same, sources,
                        Path, CAM, array, require, digest, write)
from mq188_capture import ORDERS
from mq188_bank import lookup, read
from mq188_lock import phase_receipt, code as lock_code, resume
from mq188_media import json_at, index
from mq188_summary import by_person, diagnostics


def code():
    return lock_code()+sources("186_stats","187_stats","188_summary","188_score")


def score(run,pin,bank,locks,phase,parent,out):
    order = ORDERS[phase]
    record = phase_receipt(locks,phase,parent,order,lock_code())
    require(record["panel"]==pin and record["bank"]==bank,"lock inputs")
    data = read_panel(run/"panel",pin)
    t = np.isin(data["clip"],order)
    same(np.unique(data["clip"][t]),order)
    require((data["frame"][t]%50==0).all() and record["views"]==2*int(t.sum()),"design")
    items = []
    for i in order:
        n = int((data["clip"]==i).sum()*2)
        key = json_at(index(locks,i))["key"]
        require(key["panel"]==pin and key["bank"]==bank and key["code"]==lock_code(),"lock key")
        p,_ = resume(locks,i,key,n,True)
        items.append(array(p/"pred.npz"))
    a = {k:np.concatenate([q[k] for q in items]) for k in items[0]}
    table = read(run/"bank",bank,pin)[t.repeat(2)]
    w,z = a["windows"],a["z"]
    bits = w[:,0,:2]
    margin = a["margin"]
    same(margin,lookup(table,bits))
    same(a["original"],lookup(table,z[:,0,0,:2])[:,2])
    old = history(run.parent,"184_noise")/"panel"
    receipt(old,TRAIN,train())
    ev = array(old/"eval.npz")
    rows = data["rows"][t]
    who = data["subject"][t]
    for k in ("clip","frame"):
        same(ev[k][rows],data[k][t])
    with np.load(old/"train.npz",allow_pickle=False) as f:
        same(f["subject"][rows],who)
        truth = f["s"][rows][:,CAM].reshape(-1,2)
    before = ev["held"][rows][:,CAM].reshape(-1,2)
    np.testing.assert_allclose(margin[:,:2],before,atol=1e-8,rtol=0)
    same(sign(margin[:,:2]),sign(before))
    c,b = sign(ev["target"][rows][:,CAM]).transpose(2,0,1)
    body = sign(margin[:,1]).reshape(-1,2)
    matched = lookup(table,truth*(bits!=0))[:,2]
    oracle = lookup(table,truth)[:,2]
    pred = np.column_stack((sign(margin[:,0]),sign(margin[:,2:]),w[:,0,2],
          sign(a["original"]),sign(matched),sign(oracle),z[:,0,0,2])).reshape(-1,2,len(NAMES))
    rev,eq = (ev[k][rows] for k in ("sparse_reverse","sparse_same"))
    if phase=="full":
        same([len(rows),rev.sum(),eq.sum()],[1814,377,461])
    result = by_person(pred,c,b,body,who,rev,eq,phase=="full")
    result["phase"] = phase
    result["diagnostics"] = diagnostics(z,w,truth,data["uv"][t.repeat(2)],c,who)
    out.mkdir()
    np.savez(out/"decisions.npz",rows=rows,person=who,pred=pred,body=body,c=c,b=b,
             truth=truth,margin=margin,stable=w,signs=z,reverse=rev,same=eq)
    write(out/"results.json",result)
    write(out/"seal.json",dict(code=code(),parent=parent,files={p.name:digest(p) for p in out.iterdir()}))
    print("ASPset-510",phase,"people",len(set(who)),"clips",len(order),"times",len(rows))
    for k in ("reverse","same","all"):
        r = result[k]
        print(k,r["pooled"]["times"],"C D",r["pooled"]["both"][:2],
              "person equal D-C",r["all"]["comparisons"]["D-C"])
    print("RESULT",str((out/"results.json").resolve()))
    print("score",digest(out/"seal.json"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("run","pin","bank","locks","phase","parent","out"):
        parser.add_argument(k,type=str if k in ("pin","bank","phase","parent") else Path)
    score(**vars(parser.parse_args()))
