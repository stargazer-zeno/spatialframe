"""Replay a fixed composition of the trained requester, evidence reader and fallback.

Use 'freeze RUN' before evaluating outcomes, then 'score RUN' after the sealed
reader predictions exist. Leaves override actions on their own frozen answer
path; uses the language fallback only on a retained original fallback route.
"""
from pathlib import Path
import sys
import numpy as np

import native_tool_readout_policy as study
from mirrorframe.io import read_jsonl

load,save,sha,check=study.load,study.save,study.sha,study.check
RUNS=study.official.RUNS
RULE="Use language RL only if original request action retained and original Agent has no usable marked route; otherwise use selected reader."
PAIRS=(("full","agent"),("full","old"),("full","fallback"),("full","route_fallback"),("route_fallback","fallback"),("full","matched"))


def fallback_rows(s,split,hashes):
    if split=="official":
        p=RUNS/"native_fallback_official_20261129T151141Z_pengxingchen-91"/f"seed_{s}.json"
        check(sha(p)==hashes[p],"Official fallback binding")
        return load(p)["rows"]
    src=(RUNS/"native_language_pair_20261129T104730Z_pengxingchen-91" if s==study.base.SEEDS[0] else
         RUNS/"native_fallback_rep_20261129T124528Z_pengxingchen-91"/str(s))
    parent=study.base.PARENT/str(s)/"dev_predictions.json"
    check(sha(parent)==load(Path("reports/native_joint_evidence_v1/blind_freeze.json"))["predictions"][str(s)],"Parent binding")
    p=src/"RL/dev_predictions.json";check(sha(p)==hashes[p],"Dev language binding")
    rows=[]
    for r,t in zip(load(parent),load(p),strict=True):
        check(r["id"]==t["id"] and r["agent"]==t["agent"],"Language row identity")
        rows.append(dict(id=r["id"],agent=r["agent"],available=r["available"],RL=r["agent"] if r["available"] else t["answer"]))
    return rows


def score(run):
    cfg=load(run/"composition_protocol.json")
    check(cfg["code"]==sha(__file__) and cfg["rule"]==RULE,"Composition changed")
    hashes=study.official.frozen_assets()
    for split in ("dev","official"):
        for s in study.base.SEEDS:
            p=run/f"{split}_{s}.json"
            check(sha(p)==load(run/f"{split}_seal.json")[str(s)],"Reader seal")
            aug=[]
            for r,t in zip(load(p),fallback_rows(s,split,hashes),strict=True):
                check(r["id"]==t["id"] and r["agent"]==t["agent"] and
                      (r["prior"] and r["available"])==t["available"],"Method identity")
                use=not t["available"] and r["call"]==r["prior"]
                aug.append(dict(id=r["id"],source_group=r["group"],agent=r["agent"],old=r["old"],reader=r["RL"],
                       fallback=t["RL"],language_used=use,route_fallback=t["RL"] if use else r["old"],
                       full=t["RL"] if use else r["RL"],matched=t["RL"] if use else r["CE"]))
            save(run/f"composition_{split}_{s}.json",aug)
        save(run/f"composition_{split}_seal.json",{s:sha(run/f"composition_{split}_{s}.json") for s in study.base.SEEDS})
        path=study.official.GOLD if split=="official" else Path("data/annotations/native_official_v3/val_gold.jsonl")
        gold={r["id"]:"ABCD".index(r["answer"]) for r in read_jsonl(path)}
        diffs={};stats={}
        for s in study.base.SEEDS:
            rows=load(run/f"composition_{split}_{s}.json")
            check(len(rows)==len(gold) and set(gold)=={r["id"] for r in rows},"Denominator")
            hits={a:np.array([r[a]==gold[r["id"]] for r in rows]) for a in ("agent","old","reader","fallback","route_fallback","full","matched")}
            stats[s]={a:int(v.sum()) for a,v in hits.items()}
            for a,b in PAIRS:
                diffs.setdefault(a+"-"+b,[]).append(hits[a].astype(int)-hits[b].astype(int))
        save(run/f"composition_{split}_metrics.json",dict(seeds=stats,paired=study.base._bootstrap(rows,{k:np.mean(d,axis=0) for k,d in diffs.items()})))


if __name__=="__main__":
    stage=sys.argv[1];run=Path(sys.argv[2])
    if stage=="freeze":
        check(not (run/"dev_metrics.json").exists(),"Reader already graded")
        save(run/"composition_protocol.json",dict(code=sha(__file__),rule=RULE,comparisons=PAIRS,no_selection=True))
    elif stage=="score":
        score(run)
    else:
        raise ValueError(stage)
