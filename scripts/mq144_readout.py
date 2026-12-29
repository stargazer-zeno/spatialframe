"""Measure InternVL letter spacing offline and audit a completed MQ144 probe.

python -B scripts/mq144_readout.py MQ141 GPU_RUN INPUTS NEW [--probe DIR PIN]
Without a new probe only the original BF16 values are measured. Never score.
"""
import argparse
from collections import Counter
import math
from pathlib import Path
import struct

from mq8_data import digest,dump,read
from mq77_inputs import load,seal
from mq77_policy import require
from mq144_inputs import MODES,capture,layouts,REVIEW
from mq144_probe import INPUTS


def rank(v):
    require(math.isfinite(v),"nonfinite logit")
    code,=struct.unpack(">I",struct.pack(">f",abs(v)))
    require(code&65535==0 and struct.unpack(">f",struct.pack(">I",code))[0]==abs(v),"not BF16")
    return (-1 if v<0 else 1)*(code>>16)


def letter(scores,n):
    require(len(scores)==12 or len(scores)==10 and n==2,"missing columns")
    z=[scores[i] for i in (0,1,10,11)[:n]]
    require(n in (2,4) and all(math.isfinite(v) for v in z),"native width")
    a,b=sorted(z,reverse=True)[:2]
    return None if a-b<=1e-12 else z.index(a)


def delta(first,second,n):
    a,b=letter(first,n),letter(second,n)
    slots=(0,1,10,11)[:n]
    return dict(changed=int(a!=b),switch=int(a!=b and None not in (a,b)),
                tie_to_choice=int(a is None and b is not None),
                choice_to_tie=int(a is not None and b is None),
                scores_changed=int(any(first[i]!=second[i] for i in slots)),orders=1)


def offline(records,raw):
    groups={k:Counter() for k in ("all","same_layout","changed_layout","direct_only","anchor")}
    spacing=Counter()
    focus=[]
    for r,z in zip(records,raw,strict=True):
        require(r["uid"]==z["uid"] and r["keys"]==list(z["packets"]),"sample order")
        n=r["n"]
        layout=layouts(r["lengths"],n)["mixed"][0]
        hist=r["history"]
        for j,k in enumerate(r["keys"][:n]):
            v=z["packets"][k]["scores"]
            top,runner=sorted([rank(v[i]) for i in (0,1,10,11)[:n]],reverse=True)[:2]
            spacing[str(min(3,top-runner))]+=1
            if not hist:
                continue
            before=hist["logits"][j]
            changed=(len(r["views"]),len(layout[0]),layout[1])!=(hist["views"],hist["first"],hist["pad"])
            stats=delta(before,v,n)
            stats["any10_changed"]=int(before!=v[:10])
            stats["first_tied"]=int(letter(before,n) is None)
            stats["second_tied"]=int(letter(v,n) is None)
            groups["all"].update(stats)
            groups["changed_layout" if changed else "same_layout"].update(stats)
            if hist["direct_only"]:
                groups["direct_only"].update(stats)
            if r["stratum"]=="common/local":
                groups["anchor"].update(stats)
                focus.append(dict(shift=j,old_margin=before[1]-before[0],new_margin=v[1]-v[0],
                                  old_steps=rank(before[1])-rank(before[0]),
                                  new_steps=rank(v[1])-rank(v[0])))
    require(sum(spacing.values())==46 and groups["all"]["orders"]==18 and len(focus)==2,"denominator")
    return dict(bf16_gaps=spacing,historical=groups,focus=focus)


def comparisons(r):
    n=r["n"]
    group,pad=layouts(r["lengths"],n)["mixed"][0]
    direct=max(r["lengths"][:n])
    for view in ("joint","isolated"):
        for a,b,moved in (("mixed","copies",len(group)>n),("copies","padded",len(group)>n),
                          ("padded","direct",pad!=direct),("direct","single",True)):
            yield view+"_"+a+"_"+b,(view,a),(view,b),moved
    for mode in MODES:
        yield "vision_"+mode,("joint",mode),("isolated",mode),len(r["views"])>1


def analyze(records,raw,packets):
    ledger=Counter()
    check=Counter()
    contrasts={}
    modes={}
    max_err=0.
    focus={}
    for r,z,data in zip(records,raw,packets,strict=True):
        require(data["uid"]==r["uid"]==z["uid"] and data["views"]==len(r["views"]),"probe row")
        ledger.update(data["bill"])
        n=r["n"]
        check["visual_changed"]+=int(len(set(data["visual_hashes"]))>1)
        require(data["views"]>1 or len(set(data["visual_hashes"]))==1,"reused view")
        require(len(data["joint"]["mixed"])==len(r["keys"]),"raw count")
        for k,p in zip(r["keys"],data["joint"]["mixed"],strict=True):
            check["first_inputs"]+=1
            check["first_exact"]+=int(p["native"]==z["packets"][k]["scores"])
        for view in ("joint","isolated"):
            for mode in MODES:
                name=view+"_"+mode
                stats=modes.setdefault(name,Counter())
                entries=data[view][mode]
                require(len(entries)==(len(r["keys"]) if mode=="mixed" else n),"layout row")
                for j,t in enumerate(entries[:n]):
                    native,fp,rounded=t["native"],t["fp"],t["rounded"]
                    require(all(len(v)==12 and all(math.isfinite(x) for x in v)
                                for v in (native,fp,rounded)),"all logits")
                    max_err=max(max_err,t["error"])
                    stats.update(delta(native,fp,n))
                    stats["native_ties"]+=int(letter(native,n) is None)
                    stats["fp_ties"]+=int(letter(fp,n) is None)
                    stats["roundtrip_different"]+=int(native!=rounded)
                    if r["history"] and r["history"]["direct_only"]:
                        before=r["history"]["logits"][j]
                        stats["legacy_direct"]+=1
                        stats["legacy_ten_exact"]+=int(native[:10]==before)
                        stats["legacy_answer_same"]+=int(letter(before,n)==letter(native,n))
                    if r["stratum"]=="common/local" and j==1:
                        focus[name]=dict(native_margin=native[1]-native[0],fp_margin=fp[1]-fp[0])
        for name,(u,a),(v,b),changed in comparisons(r):
            stats=contrasts.setdefault(name,Counter())
            for t,w in zip(data[u][a][:n],data[v][b][:n],strict=True):
                if not changed:
                    require(t==w,"identical inputs must reuse their result")
                    continue
                stats.update(delta(t["native"],w["native"],n))
                stats["hidden_changed"]+=int(t["hidden"]!=w["hidden"])
                stats["fp_choice_changed"]+=int(letter(t["fp"],n)!=letter(w["fp"],n))
    require(check["first_inputs"]==70 and len(focus)==10 and
            all(v["orders"]==46 and v["legacy_direct"]==12 for v in modes.values()),"coverage")
    return dict(billing=ledger,check=check,fp32_reference_max=max_err,modes=modes,
                altered_only=contrasts,focus=focus)


def main(base,run,src,out,probe):
    _,raw=capture(base,run)
    require(seal(src,INPUTS)["review"]==REVIEW,"source")
    records=load(src/"rows.json")
    tag="offline"
    if probe:
        p,h=probe
        path=Path(p)
        require(seal(path,h)["inputs"]==INPUTS,"unbound probe")
        report=analyze(records,raw,read(path/"raw.jsonl"))
        tag="precision"
    else:
        report=offline(records,raw)
    out.mkdir()
    name=tag+".json"
    dump(out/name,report)
    dump(out/"seal.json",dict(code=digest(Path(__file__)),input=INPUTS,probe=probe[1] if probe else None,
         files={name:digest(out/name)}))
    print(name,digest(out/name))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","run","src","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--probe",nargs=2)
    main(**vars(p.parse_args()))
