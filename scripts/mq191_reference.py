"""Read MQ188 locked reference projections for a sealed, CPU-only window replay.

python -B scripts/mq191_reference.py STREAM GPU LOCKS PHASE LOCK_PIN SCORED SCORE_PIN OUT
Re-use a verified intermediate via --reuse BLIND PIN, always writing a new result.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from mq180_data import sign
from mq185_check import cpu
from mq186_check import held
from mq191_input import (reference, receipt, digest, array, same, seal, sources, require, arms)
from mq191_apply import close
from mq191_stats import guide, counts, cohorts
from mq191_score import code, labels, encode, PREVIOUS


def version():
    return code()+sources("191_reference")


def check(root,r):
    bits = arms(r["stable"][:,0,:2],r["stable"][:,1,:2])
    who = (r["clip"]//30).repeat(2)
    gap = 0.
    for i in np.unique(who):
        m = who==i
        p = held(root,int(i))
        for j,b in enumerate(bits):
            gap = max(gap,close(cpu(r["x"][m],b[m],p)[0],r["table"][j,m]))
    return gap


def macro(pred,y,person,mask):
    """Equal-subject effect on paired hits. Do not assign zero to empty strata."""
    ix = np.unique(person[mask])
    hit = (pred==y).reshape(8,-1,2,8).all(2)
    d = hit[:,:,[2]].reshape(8,-1).astype(int)
    c = hit[0,:,0].astype(int)
    values = np.stack((d[0]-c,d[5]-c,d[7]-c,d[5]-d[1],d[7]-d[0]))
    per = [values[:,(person==i)&mask].mean(1) for i in ix]
    return dict(eligible=ix.tolist(),mean=np.mean(per,0).tolist() if per else None)


def run(stream,gpu,locks,phase,lock_pin,scored,score_pin,out,reuse=None):
    v = version()
    r = reference(stream,gpu,locks,phase,lock_pin)
    gap = check(stream.parent,r)
    expected = dict(rows=r["rows"],clip=r["clip"],margin=r["table"],pred=sign(r["table"]),
                    stable=r["stable"],raw=r["raw"])
    require(not out.exists(),"new directory required")
    if reuse:
        folder,pin = Path(reuse[0]),reuse[1]
    else:
        folder = out/"blind"
        folder.mkdir(parents=True)
        np.savez(folder/"blind.npz",**expected)
        seal(folder,v,parent=lock_pin,phase=phase)
        pin = digest(folder/"seal.json")
    m = receipt(folder,pin,v)
    require(m["parent"]==lock_pin and m["phase"]==phase,"prediction source")
    b = array(folder/"blind.npz")
    for k,value in expected.items():
        same(b[k],value)
    if phase=="pilot":
        require(score_pin==PREVIOUS,"pilot score")
    y,s = labels(scored,score_pin,lock_pin,b["rows"],b["clip"],b["stable"])
    same(s["signs"],b["raw"])
    same(s["margin"],b["margin"][0])
    p = s["person"]
    m = cohorts(p,s["reverse"],s["same"])
    if phase=="full":
        same(np.unique(p),np.arange(13))
        same([int(m[k].sum()) for k in ("all","reverse","same","other")],[1814,377,461,976])
    pred = b["pred"]
    z = counts(pred,y,b["stable"],s["truth"],b["clip"],m)
    strata = ("all","reverse","same","other")
    filters = {"all_people":p>=0,"without_first":p>0,"beyond_pilot_people":p>=2}
    equal = {f:{k:macro(pred,y,p,t&m[k]) for k in strata} for f,t in filters.items()}
    if reuse:
        out.mkdir()
    result = out/"scored"
    result.mkdir()
    encode(result/"reference.json",z)
    encode(result/"people.json",dict(phase=phase,guide=guide(),max_gap=gap,
                                    fields=["0-C","5-C","7-C","5-1","7-0"],equal=equal))
    seal(result,v,parent=pin,score=score_pin)
    print(phase,"views",len(y),"max gap",gap,"D",z["groups"]["all"]["D"])


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("stream","gpu","locks","phase","lock_pin","scored","score_pin","out"):
        cli.add_argument(arg,type=str if arg in ("phase","lock_pin","score_pin") else Path)
    cli.add_argument("--reuse",nargs=2)
    run(**vars(cli.parse_args()))
