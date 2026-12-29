"""Verify MQ144 output against the original GPU run and replay seven policies.

python -B scripts/mq145_precision.py MQ141 FIRST_GPU MQ144 PROBE NEW
No reference answers. The full FP32 readout replay is a post-hoc diagnostic.
"""
from collections import Counter
from pathlib import Path
import argparse
import math

from mq8_data import digest,dump,read
from mq77_inputs import load,seal
from mq77_policy import require
from mq143_smoke import status,req,columns
import mq144_probe as probe
import mq144_readout as ev

CAPTURE="2ccefe4c45b77469a26bfa44fa11ec84600847bbfdf95d13bb29f3f1f3f4ef60"
REPORT="eee54a8cbb738294cccc6f4cb21ab8ca3cdd3334474a57e1cd06561fde9ffaa3"
PLAN=Path(__file__).resolve().parents[1]/"reports/mq145_audit/protocol.md"


def path_stats(row,raw,out):
    """Distinguish choice reversals across any layouts from tie transitions."""
    n=row["n"]
    all_modes=[out[u][m] for u in ("joint","isolated") for m in ev.MODES]
    counts=Counter()
    for j in range(n):
        points=[v[j] for v in all_modes]
        counts["orders"]+=1
        for key in ("native","fp"):
            labels={ev.letter(t[key],n) for t in points}
            counts[key+"_variable"]+=int(len(labels)>1)
            counts[key+"_ever_tied"]+=int(None in labels)
            counts[key+"_reversed"]+=int(len(labels-{None})>1)
        first=points[0]
        counts["tie_resolved"]+=int(ev.letter(first["native"],n) is None and
                                    ev.letter(first["fp"],n) is not None)
        for t in points:
            changed=[s for s,(a,b) in enumerate(zip(t["rounded"],t["native"],strict=True)) if a!=b]
            counts["roundtrip_columns"]+=len(changed)
            counts["roundtrip_letter_columns"]+=sum(i in (0,1,10,11)[:n] for i in changed)
            counts["roundtrip_choice"]+=int(ev.letter(t["rounded"],n)!=ev.letter(t["native"],n))
            best,second=sorted([t["fp"][i] for i in (0,1,10,11)[:n]],reverse=True)[:2]
            require(math.isfinite(t["error"]) and t["error"]>=0,"projection error")
            counts["fp_gap_above_error"]+=int(best-second>2*t["error"]+1e-12)
    require(len(raw["packets"])==len(out["joint"]["mixed"]),"all paid inputs")
    return counts


def replay(items,z,probe_row,first):
    jobs=z["jobs"]
    effects={a:Counter() for a in req.api.ARMS}
    both={}
    for key in ("native","fp"):
        packets={k:dict(p,scores=t[key]) for (k,p),t in
                 zip(z["packets"].items(),probe_row["joint"]["mixed"],strict=True)}
        both[key]=req.decode(items,jobs,packets,"iv")
    require(first==both["native"],"nonreproducing policy replay")
    for a,c in effects.items():
        ref,test=both["native"][a],both["fp"][a]
        require(ref["fees"]==test["fees"],"changed logical charges")
        x,y=ref["answers"],test["answers"]
        c.update(original_changed=int(x[0]!=y[0]),original_blank=int(not x[0]),fp_original_blank=int(not y[0]),
                 native_stable=int(status(x)=="stable"),fp_stable=int(status(y)=="stable"),
                 orders=len(x),native_blank=x.count(""),fp_blank=y.count(""),
                 changed=sum(p!=q for p,q in zip(x,y,strict=True)),
                 switched=sum(bool(p and q and p!=q) for p,q in zip(x,y,strict=True)))
    return effects


def main(base,run,audit,live,out):
    require((live/"exit").read_text().strip()=="0","incomplete")
    head=seal(live/"capture",CAPTURE)
    report=seal(live/"analysis",REPORT)
    cfg=load(live/"capture/config.json")
    require(head["inputs"]==report["input"]==probe.INPUTS and report["probe"]==CAPTURE and
            head["code"]==digest(Path(probe.__file__)) and report["code"]==digest(Path(ev.__file__)),
            "code or archive mismatch")
    require(cfg["revision"]==probe.REVISIONS["iv"] and cfg["ids"]==columns("iv") and
            cfg["seed"]==probe.SEED and cfg["attention"]=="sdpa" and
            cfg["uuid"]==(live/"device").read_text().strip() and
            cfg["name"]==load(run/"iv/config.json")["name"] and
            cfg["transformers"]=="4.57.3" and cfg["torch"]=="2.6.0+cu124","device or model")
    rows,first=probe.capture(base,run)
    seal(audit/"inputs",probe.INPUTS)
    cases=load(audit/"inputs/rows.json")
    measured=read(live/"capture/raw.jsonl")
    result=ev.analyze(cases,first,measured)
    require(result==load(live/"analysis/precision.json"),"summary differs")
    require(result["billing"]==load(audit/"expected.json")==dict(
        batches=132,inputs=296,padded=447176,tiles=234,visual_batches=28),"call budget")
    effects={a:Counter() for a in req.api.ARMS}
    stats=Counter()
    decisions=load(run/"review/iv.json")["decisions"]
    observed=read(run/"observed/data.jsonl")
    for r,u,v,w,x,y in zip(rows,cases,first,measured,observed,decisions,strict=True):
        require(r["uid"]==u["uid"]==v["uid"]==w["uid"]==x["uid"] and
                u["keys"]==list(v["packets"]),"row alignment")
        diff=path_stats(u,v,w)
        diff["questions"]=1
        diff["changed_question_native"]=int(diff["native_variable"]>0)
        diff["changed_question_fp"]=int(diff["fp_variable"]>0)
        if r["stratum"]=="common/local":
            diff["anchor_visual_equal"]=int(w["visual_hashes"][0]==w["visual_hashes"][1])
        stats.update(diff)
        if result["check"]["first_exact"]==70:
            for arm,bill in replay(x["items"],v,w,y).items():
                effects[arm].update(bill)
    require(stats["questions"]==21 and stats["orders"]==46,"coverage")
    info=dict(paths=stats,policies=effects if result["check"]["first_exact"]==70 else None,
              seconds=head["seconds"],load_seconds=head["load_seconds"],peak_bytes=head["peak_allocated"])
    out.mkdir()
    dump(out/"effects.json",info)
    dump(out/"seal.json",dict(capture=CAPTURE,analysis=REPORT,plan=digest(PLAN),code=digest(Path(__file__)),
                             files={"effects.json":digest(out/"effects.json")}))
    print(stats)
    print(effects)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","run","audit","live","out"):
        p.add_argument(key,type=Path)
    main(**vars(p.parse_args()))
