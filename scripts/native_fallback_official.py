"""Evaluate a single locked fallback-only language update on the historical official questions.

Run protocol/seed/grade with an isolated run directory. Reconstruct the frozen Agent,
score raw fallback views with matched checkpoints, and seal all three runs before grading.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
import native_language_pair as pair
from audit_native_language_pair import audit
from report_semantic_gain import _bootstrap

d,t,shared=pair.d,pair.t,pair.shared
ROOT=Path("artifacts/runs")
FIRST=ROOT/"native_language_pair_20261129T104730Z_pengxingchen-91"
REPS=ROOT/"native_fallback_rep_20261129T124528Z_pengxingchen-91"


def protocol(out):
    out.mkdir(parents=True,exist_ok=False)
    d.immutable(out/"protocol.json",dict(code=d.sha(__file__),replication=d.sha(REPS/"protocol.json"),
        prior_official=d.sha(shared.TEST/"blind.json"),seeds=shared.SEEDS,items=1107,
        scope="historically exposed official split; exploratory. First seed used for discovery on dev. All seeds reported irrespective of dev results.",
        rule="use fixed Agent when available; on original-image route add matched model minus original SFT scores to Agent logits; no threshold or search",
        objectives=["RL versus Agent","RL versus matched CE"],gold_hash=d.load(shared.TEST/"protocol.json")["gold_expected"]))


def verify(out):
    p=d.load(out/"protocol.json")
    d.check(p["code"]==d.sha(__file__) and p["prior_official"]==d.sha(shared.TEST/"blind.json") and
            p["replication"]==d.sha(REPS/"protocol.json"),"Protocol binding changed")
    return p


def predict(out,s):
    verify(out);src=FIRST if s==shared.SEEDS[0] else REPS/str(s)
    d.check(audit(src)["matched_steps"]==281,"Training audit incomplete")
    if src!=FIRST:d.check(d.load(src/"fallback_metrics.json")["pair_steps"]==281,"Replication not audited")
    items=d.load(shared.TEST/"items.json")
    ev=t.j.joint.evidence_map(shared.TEST/"evidence.json",items,"dev",d.sha(shared.TEST/"evidence.json"))
    rows=d.rows_for(items,d.official_scores(shared.TEST,items,s),ev,s)
    frozen=shared.TEST/f"pred_{s}.json"
    d.check(d.sha(frozen)==d.load(shared.TEST/"blind.json")[str(s)],"Official Agent binding")
    old=d.load(frozen)["rows"]
    d.check(len(rows)==1107 and all(r["id"]==o["id"] and r["single"]==o["single"] and r["agent"]==o["parent"] for r,o in zip(rows,old,strict=True)),"Official Agent replay failed")
    idx=[j for j,r in enumerate(rows) if not r["available"]]
    views=pair.make_views([items[j] for j in idx],[rows[j] for j in idx])
    d.check(all(v["image"]==items[j]["image"] and not v["crop"] for v,j in zip(views,idx,strict=True)),"Not raw fallback")
    cfg=d.load(t.j.OLD/"protocol.json")["weights"]
    a=next(a for a in cfg["adapters"] if a["seed"]==s);path=Path(a["adapter"])
    d.check(d.sha(path)==a["sha256"]==d.load(src/"protocol.json")["adapter"],"SFT identity")
    model,proc,gpu=pair.smoke.load_new_model(cfg["base"],path.parent)
    pair.copy_start(model,path.parent,"reference_copy")
    def logits():
        with torch.no_grad():return [pair.smoke.forward(model,proc,v).cpu().numpy() for v in views]
    ref=logits()
    preds=[dict(id=r["id"],single=r["single"],agent=r["agent"],available=r["available"],RL=r["agent"],CE=r["agent"]) for r in rows]
    paths={}
    for arm in ("RL","CE"):
        name=arm.lower()+"_pair";dest=src/arm/name
        ck=dest/"adapter_model.safetensors";paths[arm]=d.sha(ck)
        d.check(paths[arm]==d.load(dest.parent/"freeze.json")["adapter"],"Answer checkpoint hash")
        model.load_adapter(str(dest),adapter_name=name,is_trainable=False);model.set_adapter(name);model.eval()
        disk=load_file(str(ck));ps={k:p for k,p in model.named_parameters() if "."+name+"." in k}
        d.check(len(ps)==len(disk)==112,"Language tensors")
        for k,p in ps.items():p.data=disk[k.replace("."+name+".",".")].to(device=p.device,dtype=torch.float32)
        for j,z,z0 in zip(idx,logits(),ref,strict=True):
            v=np.array(rows[j]["base_logits"])+(z-z0)
            preds[j][arm]=t.j.old.evidence.choose(v,items[j]["options"])
    d.immutable(out/f"seed_{s}.json",dict(seed=s,checkpoints=paths,raw_count=len(idx),gpu=gpu,rows=preds))


def grade(out):
    p=verify(out);frozen={str(s):d.sha(out/f"seed_{s}.json") for s in shared.SEEDS}
    d.immutable(out/"blind.json",frozen)
    items=d.load(shared.TEST/"inputs.json")
    path=t.DATA/"test_gold.jsonl";d.check(d.sha(path)==p["gold_hash"],"Official label hash")
    gold={r["id"]:r["answer"] for r in t.read_jsonl(path)}
    d.check(len(items)==len(gold)==len({i["id"] for i in items})==1107,"Denominator")
    y=np.array(["ABCD".index(gold[i["id"]]) for i in items]);summary={};deltas={}
    for s in shared.SEEDS:
        file=out/f"seed_{s}.json";d.check(d.sha(file)==frozen[str(s)],"Blind prediction changed")
        rr=d.load(file)["rows"]
        d.check([v["id"] for v in rr]==[i["id"] for i in items],"Official row order")
        hits={k:np.array([v[k] for v in rr])==y for k in ("single","agent","RL","CE")}
        avail=np.array([v["available"] for v in rr]);summary[s]={}
        for k,mask in [("all",np.full(len(y),True)),("raw",~avail),("marked",avail),*[(c,np.array([i["category"]==c for i in items])) for c in ("human","animal")]]:
            summary[s][k]=dict(n=int(mask.sum()),**{m:int(h[mask].sum()) for m,h in hits.items()})
        for a,b in (("agent","single"),("RL","agent"),("RL","CE")):
            diff=hits[a].astype(int)-hits[b].astype(int);key=a+"-"+b
            deltas.setdefault(key,[]).append(diff);summary[s][key]=dict(fixed=int(sum(diff>0)),harmed=int(sum(diff<0)))
    d.immutable(out/"metrics.json",dict(counts=summary,paired=_bootstrap(items,{k:np.mean(v,axis=0) for k,v in deltas.items()})))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["protocol","seed","grade"]);cli.add_argument("out",type=Path);cli.add_argument("--seed",type=int,choices=shared.SEEDS)
    a=cli.parse_args()
    if a.stage=="protocol":protocol(a.out)
    elif a.stage=="seed":predict(a.out,a.seed)
    else:grade(a.out)
