"""Train and evaluate the preregistered joint evidence heads on three earlier, independently frozen SFTs.

CLI: run_native_joint_evidence.py prepare|smoke|run RUN [--old OLD_CHAIN --train-public JSON --dev-public-run DEV].
All operations use CPU. The old adapters, old heads, visual observations and original official test are immutable.
The run command only opens development answers once all six new heads and all blind responses are bound.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np
import mirrorframe
from mirrorframe.pipeline_full import atom, exclusive
import native_chain_analysis as old
from native_chain_scores import SEEDS, VIEWS_HASH, check,digest,load,sha,scores_checked
from eval_native_gain_gate import labels,immutable
import native_joint_evidence as joint
import report_native_joint_evidence as reporter

ROOT=Path(__file__).resolve().parents[1]
BASE=Path("/root/nas/spatialframe_tasks")
OLD=BASE/"native-chain-replication-v1/artifacts/runs/native_chain_replication_20261124T171331Z_pengxingchen-91"
MAIN=BASE/"visual-agent-rl-v1/artifacts/runs"
TRAIN_PUBLIC=MAIN/"animal_pose_replication_20261124T171023Z_pengxingchen-91/public_evidence.json"
DEV_PUBLIC=MAIN/"animal_pose_development_20261124T174239Z_pengxingchen-91"
SEMANTIC=BASE/"native-semantic-replication-v1/artifacts/runs/semantic_gain_20261124T160725Z_pengxingchen-91"
VIEWS=MAIN/"native_gain_gate_20261124T154544Z_pengxingchen-91"
PREREG="d05981e353ce4baed70aceb551fa50ded2f21444"
OLD_SOURCE="313a5203f57b156a6c98bdb59adc25a65f6cb397"
FILES=("scripts/native_joint_evidence.py","scripts/run_native_joint_evidence.py","scripts/report_native_joint_evidence.py",
       "scripts/native_chain_analysis.py","scripts/native_chain_scores.py","scripts/native_semantic_evidence.py",
       "scripts/run_semantic_gain_study.py","scripts/eval_native_gain_gate.py","src/mirrorframe/native_outcome_bandit.py",
       "src/mirrorframe/native_gain_gate.py","scripts/report_semantic_gain.py")
HISTORICAL_TRAIN_FEATURES="33b33d5a8235baa2107ab6c84137fdd66a112ac62e07bc5e152c1014b90e3fc8"


def now():
    return datetime.now(timezone.utc).isoformat()


def public_rows(old_run,split):
    name=split+"_public.json"
    p=load(old_run/"preparation.json")
    check(p["release"][split]==sha(old_run/name) and p["assets_protocol"]==VIEWS_HASH,"Wrong upstream evidence release")
    rows=load(old_run/name)
    check(len(rows)==len({r["id"] for r in rows})=={"train":2247,"dev":556}[split],"Public data denominator")
    return rows


def training_resource_cost():
    """Read only the frozen cost sections of the already published training collection."""
    root=BASE/"visual-agent-rl-v1/reports"
    path=root/"animal_blind_replication_v1/metrics.json"
    initial=root/"animal_blind_pose_v1/metrics.json"
    check(sha(path)=="2af026aa3227efec95f0c703402846911b2b570baa02597ff31cb80539ca0c9a" and
          sha(initial)=="11d6ff577060c4ad66db1821d0d36616c9771c265eac524ee9c076dd7719609a","Training collection cost release changed")
    data=load(path)
    pilot=load(initial)
    rep=data["replication_cost"]; pc=data["pilot_cost"]
    check(pilot["api_attempts"]==pc["attempts"],"Historical pilot cost mismatch")
    return dict(pilot=pc,replication=rep,unique_pose_images=pilot["rows"]+rep["unique_request_images"],
                attempts=pc["attempts"]+rep["attempts"],source_hashes=[sha(path),sha(initial)])


def prepare(out,old_run,training,development):
    check(Path.cwd()==ROOT and Path(mirrorframe.__file__).resolve().parent==ROOT/"src/mirrorframe","Wrong checkout")
    old_meta=load(old_run/"preparation.json")
    check(all(sha(ROOT/k)==v for k,v in old_meta["code"].items()),"Old frozen runner drift")
    training_rows=public_rows(old_run,"train")
    e=joint.evidence_map(training,training_rows,"train",joint.TRAIN_SHA)
    check(len(e)==674,"No complete public animal training coverage")
    protocol=dict(preregistration=PREREG,preregistration_plan_blob=subprocess.check_output(["git","rev-parse",PREREG+":docs/implementation_plan.md"],text=True).strip(),
              old_source=OLD_SOURCE,old_run=str(old_run),old_preparation=sha(old_run/"preparation.json"),train_public=str(training),
              train_public_sha256=joint.TRAIN_SHA,training_cost=training_resource_cost(),developer_public_run=str(development),features=list(joint.FEATURE_NAMES),
              score_views=dict(frozen=VIEWS_HASH,readout="per-order normalized then semantic aligned; tied winner vote divided equally; ddof=0"),
              routes="old15 fixed; first=old request OR public animal four-way eligibility; second=audited visible target",
              primary="three independent original-order SFT->strong Agent->RL; matched direct, RL vs CE, old Agent controls",
              seed=list(SEEDS),seeds_per_model=1,development_draws=2000,development_draw_seed=20260920,
              code={k:sha(ROOT/k) for k in FILES})
    immutable(out/"protocol.json",protocol)
    return protocol


def score_rows(old_run,split,items,seed):
    folder=old_run/str(seed)/"scores"
    meta=load(folder/(split+"_freeze.json"))
    binding=digest(dict(protocol=sha(old_run/"protocol.json"),seed=seed,split=split))
    records=[load(folder/split/(r["id"]+".json")) for r in items]
    check(meta["sha256"]==digest(records) and meta["binding"]==binding,"Cross-seed score or split mismatch")
    return [scores_checked(row,item,binding) for item,row in zip(items,records,strict=True)]


def cpu_smoke(out,old_run,training,development):
    prepare(out,old_run,training,development)
    items=public_rows(old_run,"train")
    public=joint.evidence_map(training,items,"train",joint.TRAIN_SHA)
    check(sha(SEMANTIC/"train_inputs.json")==HISTORICAL_TRAIN_FEATURES,"Unexpected old smoke weight/features")
    check(sha(VIEWS/"protocol.json")==VIEWS_HASH,"Different smoke source")
    all_old={r["id"]:r for r in load(SEMANTIC/"train_inputs.json")}
    used=[r for r in items if r["id"] in public and public[r["id"]]["stage"]=="pilot64"]
    check(len(used)==64,"Locked pilot sample")
    rows=[]
    for item in used:
        p=all_old[item["id"]]
        legacy=dict(p,agent=p["parent"],visual=p["visual_agent"],zero=p["geo_zero"])
        scores=load(VIEWS/"scores/train"/(item["id"]+".json"))
        check(scores["binding"]==VIEWS_HASH and scores["rotations_sha256"]==digest(scores["rotations"]),"Wrong smoke scores")
        rows.append(joint.enhance(item,legacy,scores["rotations"],public[item["id"]]))
    gold=labels("train",{r["id"]:len(r["options"]) for r in items})
    dest=out/"cpu_smoke";dest.mkdir(exist_ok=True)
    heads=old.train_heads(dest,rows,gold,SEEDS[0],sha(out/"protocol.json"))
    for m in ("RL","CE"):
        trained=old.bandit.Head.from_dict(load(dest/m/"head.json")["body"])
        for row in rows:
            check(0<=old.evidence.choose(trained.logits(row["base_logits"],row["features"]),row["options"])<4,"Blind smoke inference failed")
    immutable(dest/"receipt.json",dict(n=len(rows),seed=SEEDS[0],historical_only=True,matched=sum(r["matched"] for r in rows),
               fallback=sum(not r["matched"] for r in rows),head_dimensions=len(joint.FEATURE_NAMES),heads=heads,rows_sha256=digest(rows),
               sampled=load(dest/"RL/replay.json"),old_features=HISTORICAL_TRAIN_FEATURES,asset=joint.TRAIN_SHA))


def frozen_upstream(old_run,development):
    state=load(old_run/"status.json")
    check((state["status"],state["stage"])==("complete","unittest"),"Original independent computation incomplete")
    all_old=load(old_run/"all_chains_frozen.json")
    check(all_old["chains"]=={str(s):old.validate_chain(old_run,s) for s in SEEDS},"Changed independent chains")
    check(all_old["protocol"]==sha(old_run/"protocol.json"),"Original protocol changed")
    model=load(old_run/"protocol.json")["weights"]
    from native_chain_scores import freeze_adapters
    check(model==freeze_adapters(Path(model["upstream"])),"Three frozen SFTs changed")
    d=load(development/"status.json")
    check((d["status"],d["stage"])==("complete","audited"),"Unscored public development collector incomplete")
    freeze=load(development/"public_evidence_freeze.json")
    check(freeze["rows"]==556 and freeze["evidence_sha256"]==sha(development/"public_evidence.json") and
          freeze["protocol_sha256"]==sha(development/"protocol.json"),"Unaudited public evidence")
    return dict(old_protocol=all_old["protocol"],old_chains=all_old["chains"],sft_freeze=model["freeze_sha256"],
                adapters={str(a["seed"]):a["sha256"] for a in model["adapters"]},
                development_public_sha256=freeze["evidence_sha256"],development_freeze=sha(development/"public_evidence_freeze.json"))


def train_seed(out,old_run,seed,items,public):
    dest=out/str(seed);dest.mkdir(exist_ok=True)
    scores=score_rows(old_run,"train",items,seed)
    path=old_run/str(seed)/"train_features.json"
    old_freeze=load(old_run/str(seed)/"chain_freeze.json")
    check(sha(path)==old_freeze["train_features"],"Old 15-feature parent changed")
    legacy=load(path)
    rows=[joint.enhance(item,parent,rotations,public.get(item["id"])) for item,parent,rotations in zip(items,legacy,scores,strict=True)]
    immutable(dest/"train_features.json",rows)
    gold=labels("train",{r["id"]:r["n"] for r in rows})
    heads=old.train_heads(dest,rows,gold,seed,sha(out/"study_freeze.json"))
    immutable(dest/"chain_freeze.json",dict(seed=seed,heads=heads,weight_parent=old.validate_chain(old_run,seed),
              train_scores=sha(old_run/str(seed)/"scores/train_freeze.json"),train_features=sha(dest/"train_features.json"),
              protocol=sha(out/"study_freeze.json")))


def verify_seed(out,seed):
    folder=out/str(seed)
    freeze=load(folder/"chain_freeze.json")
    check(freeze["seed"]==seed and freeze["protocol"]==sha(out/"study_freeze.json") and
          freeze["train_features"]==sha(folder/"train_features.json"),"Unfrozen new chain")
    for m in ("RL","CE"):
        for field,path in [("head","head.json"),("trace","trace.jsonl.gz"),("replay","replay.json")]:
            check(freeze["heads"][m][field]==sha(folder/m/path),"Changed six-arm trace or model")
    return sha(folder/"chain_freeze.json")


def verify_freeze(out):
    frozen=load(out/"heads_freeze.json")
    check(frozen["study"]==sha(out/"study_freeze.json") and frozen["chains"]=={str(s):verify_seed(out,s) for s in SEEDS},"Incomplete joint heads")
    return frozen


def predict_seed(out,old_run,seed,items,public):
    check(verify_freeze(out)["chains"][str(seed)]==verify_seed(out,seed),"Invalid blind prediction input")
    dest=out/str(seed)
    old_dest=old_run/str(seed)
    binding=load(old_dest/"dev_binding.json")
    check(binding["chain"]==old.validate_chain(old_run,seed) and binding["predictions"]==sha(old_dest/"dev_predictions.json") and
          binding["scores"]==sha(old_dest/"scores/dev_freeze.json"),"Old blind comparator mismatch")
    raw=score_rows(old_run,"dev",items,seed)
    qs=[old.question(item,row) for item,row in zip(items,raw,strict=True)]
    cached=load(old_dest/"dev_predictions.json")
    rules=old.gate.Policy.from_dict(load(old_dest/"policy.json"))
    decisions=old.decisions(items,qs,rules)
    heads={m:old.bandit.Head.from_dict(load(dest/m/"head.json")["body"]) for m in ("RL","CE")}
    preds=[]
    for item,rotations,p,original in zip(items,raw,decisions,cached,strict=True):
        check(all(p[k]==original[k] for k in ("id","source_group","n","single","direct","visual","zero","agent","request","available")),
              "Original per-question decision differs")
        r=joint.enhance(item,p,rotations,public[item["id"]])
        pr={k:v for k,v in r.items() if k not in ("features","base_logits","options")}
        pr.update(base=original["base"],old_RL=original["RL"],old_CE=original["CE"])
        for m,h in heads.items():
            pr[m]=old.evidence.choose(h.logits(r["base_logits"],r["features"]),r["options"])
        preds.append(pr)
    immutable(dest/"dev_predictions.json",preds)
    return sha(dest/"dev_predictions.json")


def controller(out,old_run,training,development):
    with exclusive(out):
        step="binding"
        def status(active):
            atom(out/"status.json",dict(stage=step,status=active,host=socket.gethostname(),pid=os.getpid(),utc=now()))
        try:
            status("running")
            prep=prepare(out,old_run,training,development)
            assets=frozen_upstream(old_run,development)
            immutable(out/"study_freeze.json",dict(protocol=sha(out/"protocol.json"),assets=assets))
            train=public_rows(old_run,"train")
            tr=joint.evidence_map(training,train,"train",joint.TRAIN_SHA)
            dev=public_rows(old_run,"dev")
            dv=joint.evidence_map(development/"public_evidence.json",dev,"dev",assets["development_public_sha256"])
            for seed in SEEDS:
                step=f"train_{seed}";status("running")
                train_seed(out,old_run,seed,train,tr)
            immutable(out/"heads_freeze.json",dict(study=sha(out/"study_freeze.json"),chains={str(s):verify_seed(out,s) for s in SEEDS}))
            step="blind_development";status("running")
            receipt=load(development/"public_evidence_freeze.json")
            cost=dict(physical_gpu_forwards_by_this_study=0,api_calls_by_this_study=0,upstream_collection=receipt,
                      deployment_first=sum(bool(r["target_request"]) for r in dv.values()),
                      deployment_blind_pose=sum(bool(r["pose_request"]) for r in dv.values()),
                      train_historical_pose_receipts=sum(r["pose_receipt_sha256"] is not None for r in tr.values()),
                      train_logical_target=sum(joint.eligible(r) for r in train),
                      train_logical_pose=sum(r["target_box"] is not None for r in tr.values()))
            cost_path=development/"public_audit.json"
            public_cost=load(cost_path)
            check(public_cost["evidence_sha256"]==assets["development_public_sha256"] and
                  public_cost["has_answer_labels"] is False and public_cost["has_model_scores"] is False and
                  public_cost["logical_target_requests"]==cost["deployment_first"] and
                  public_cost["logical_pose_requests"]==cost["deployment_blind_pose"],"Invalid physical/logical cost linkage")
            cost["development_collection"]={k:public_cost[k] for k in ("logical_target_requests","logical_pose_requests",
                 "new_physical_target_requests","new_physical_pose_images","physical_pose_attempts","http_statuses",
                 "usage","request_component_seconds")}
            cost["development_collection_sha256"]=sha(cost_path)
            cost["train_collector"]=prep["training_cost"]
            cost["train_preexisting_first_views"]=len(tr)
            check(cost["train_historical_pose_receipts"]==prep["training_cost"]["unique_pose_images"],
                  "Frozen train observation resource counts differ")
            immutable(out/"public_dev_freeze.json",dict(evidence=assets["development_public_sha256"],upstream=assets["development_freeze"],
                      source_hashes={str(s):sha(old_run/str(s)/"scores/dev_freeze.json") for s in SEEDS},cost=cost))
            predictions={str(s):predict_seed(out,old_run,s,dev,dv) for s in SEEDS}
            immutable(out/"blind_freeze.json",dict(chains=sha(out/"heads_freeze.json"),development=sha(out/"public_dev_freeze.json"),predictions=predictions))
            step="report";status("running")
            reporter.report(out)
            step="unittest";status("running")
            with (out/"final_unittest.log").open("w") as stream:
                subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],check=True,stdout=stream,stderr=subprocess.STDOUT)
            status("complete")
        except Exception as exc:
            atom(out/"status.json",dict(stage=step,status="stopped",error=repr(exc),utc=now()))
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","smoke","run"))
    p.add_argument("run",type=Path);p.add_argument("--old",type=Path,default=OLD)
    p.add_argument("--train-public",type=Path,default=TRAIN_PUBLIC)
    p.add_argument("--dev-public-run",type=Path,default=DEV_PUBLIC)
    a=p.parse_args();out=a.run.resolve();out.mkdir(parents=True,exist_ok=True)
    params=(out,a.old.resolve(),a.train_public.resolve(),a.dev_public_run.resolve())
    if a.stage=="run": controller(*params)
    else:
        with exclusive(out):
            (prepare if a.stage=="prepare" else cpu_smoke)(*params)


if __name__=="__main__":
    main()
