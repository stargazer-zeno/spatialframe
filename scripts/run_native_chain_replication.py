"""Run an independently seeded SFT → visual Agent → answer-head replication.

Use from this checkout: python scripts/run_native_chain_replication.py prepare RUN VIEWS
or smoke RUN VIEWS for CPU-only checks. After the upstream SFT controller has frozen all
three adapters use run RUN VIEWS --upstream SFT_RUN. Commands exit if resources are busy.
Each GPU scoring worker starts in a fresh process. Existing bound per-item scores and
immutable heads can be verified and resumed. The old official test is never loaded.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

import mirrorframe
import native_chain_analysis as analysis
import native_chain_scores as scoring
from eval_native_gain_gate import immutable
from mirrorframe.pipeline_full import atom, exclusive
from native_chain_scores import SEEDS, check, digest, load, sha

ROOT=Path(__file__).resolve().parents[1]
FILES=("scripts/run_native_chain_replication.py","scripts/native_chain_analysis.py","scripts/native_chain_scores.py",
       "scripts/run_semantic_gain_study.py","scripts/native_semantic_evidence.py","scripts/report_semantic_gain.py",
       "scripts/native_human_pose_policy.py","scripts/native_answer_rl.py","scripts/eval_native_sft_v1.py",
       "scripts/score_native_gain_gate.py","scripts/eval_native_gain_gate.py","scripts/annotation/native_official.py",
       "src/mirrorframe/native_gain_gate.py","src/mirrorframe/native_outcome_bandit.py","src/mirrorframe/tool_recovery_v5.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare(run,views):
    check(Path.cwd()==ROOT and Path(mirrorframe.__file__).resolve().parent==ROOT/"src/mirrorframe","Wrong checkout/environment")
    by_split={s:scoring.public_inputs(views,s) for s in scoring.N}
    for field in ("id","image_sha256","source_group"):
        check(not ({r[field] for r in by_split["train"]}&{r[field] for r in by_split["dev"]}),"Train/dev overlap: "+field)
    for s,items in by_split.items():
        immutable(run/(s+"_public.json"),items)
    info=dict(views=str(views),assets_protocol=sha(views/"protocol.json"),
              readout=scoring.readout_binding(views),release={s:sha(run/(s+"_public.json")) for s in by_split},counts={s:len(a) for s,a in by_split.items()},
              code={name:sha(ROOT/name) for name in FILES},seeds=list(SEEDS),
              scientific_scope="historically exposed native-original development, three independently trained SFTs, frozen same-input outcome controls",
              split_labels="training only until six paired answer heads and 3 development predictions are frozen",
              bootstraps=2000,bootstrap_seed=20260920)
    immutable(run/"preparation.json",info)
    return info


def cpu_smoke(run,views):
    """Use independent archived training logits only in the smoke folder; never in a formal seed cache."""
    prepare(run,views)
    items=load(run/"train_public.json")
    order=np.random.default_rng(20260920).choice(len(items),64,replace=False)
    sample=[items[int(i)] for i in order]
    qs=[]
    for item in sample:
        scoring.validated_pixels(item)
        saved=load(views/"scores/train"/(item["id"]+".json"))
        check(saved["binding"]==scoring.VIEWS_HASH and saved["rotations_sha256"]==digest(saved["rotations"]),"Smoke scores not bound to their source")
        qs.append(analysis.question(item,saved["rotations"]))
    from eval_native_gain_gate import labels, train_policy
    gold=labels("train",{r["id"]:len(r["options"]) for r in items})
    policy=train_policy(qs,gold)
    rows=analysis.decisions(sample,qs,policy)
    dest=run/"cpu_smoke"
    heads=analysis.train_heads(dest,rows,gold,SEEDS[0],sha(run/"preparation.json"))
    for method in ("RL","CE"):
        model=analysis.bandit.Head.from_dict(load(dest/method/"head.json")["body"])
        for r in rows:
            idx=analysis.evidence.choose(model.logits(r["base_logits"],r["features"]),r["options"])
            check(0<=idx<r["n"],"Invalid smoke answer")
    immutable(dest/"receipt.json",dict(samples=len(rows),scores="historical train-only, CPU smoke only",
             seed=SEEDS[0],heads=heads,usable=sum(r["available"] for r in rows),ids=[r["id"] for r in rows],
             real_geometry=sum(r["side"] is not None for r in rows),checks="real images and tool records; fitted gate, two replayed heads, inference"))
    return load(dest/"receipt.json")


def freeze_protocol(run,views,upstream):
    prepared=prepare(run,views)
    weights=scoring.freeze_adapters(upstream)
    protocol=dict(inputs=sha(run/"preparation.json"),code=prepared["code"],seeds=list(SEEDS),weights=weights,
                  score_rule="every direct and available marked rotation freshly forwarded, including shift zero")
    immutable(run/"protocol.json",protocol)
    return protocol


def worker(run,views,upstream,seed,split):
    protocol=load(run/"protocol.json")
    check(protocol["inputs"]==sha(run/"preparation.json") and protocol["weights"]==scoring.freeze_adapters(upstream),"Different seed set")
    prep=load(run/"preparation.json")
    check(prep["assets_protocol"]==sha(views/"protocol.json") and prep["code"]=={p:sha(ROOT/p) for p in FILES},"Source drift")
    check(sha(run/(split+"_public.json"))==prep["release"][split],"Input mutation")
    if split=="dev":
        check(load(run/"all_chains_frozen.json")["chains"]=={str(s):analysis.validate_chain(run,s) for s in SEEDS},"Fit all arms first")
    scoring.score_split(run,split,load(run/(split+"_public.json")),protocol,seed)


def controller(run,views,upstream):
    with exclusive(run):
        step="check_upstream"
        def status(active):
            atom(run/"status.json",dict(status=active,stage=step,host=platform.node(),controller=os.getpid(),utc=now()))
        try:
            # A premature invocation exits here rather than reserving hardware.
            scoring.freeze_adapters(upstream)
            status("running")
            p=freeze_protocol(run,views,upstream)
            def score(seed,split):
                cmd=[sys.executable,str(Path(__file__).resolve()),"worker",str(run),str(views),
                     "--upstream",str(upstream),"--seed",str(seed),"--split",split]
                log=run/(f"{seed}_{split}.log")
                with log.open("a") as out:
                    print(now(),cmd,file=out,flush=True)
                    subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True)
            train=load(run/"train_public.json")
            for seed in SEEDS:
                step=f"score_train_{seed}";status("running")
                score(seed,"train")
                step=f"fit_chain_{seed}";status("running")
                analysis.fit_chain(run,train,seed)
            immutable(run/"all_chains_frozen.json",dict(protocol=sha(run/"protocol.json"),
                      upstream=p["weights"]["freeze_sha256"],chains={str(s):analysis.validate_chain(run,s) for s in SEEDS}))
            dev=load(run/"dev_public.json")
            base=scoring.base_predictions(dev,p["weights"]["base"])
            for seed in SEEDS:
                step=f"predict_dev_{seed}";status("running")
                score(seed,"dev")
                analysis.predict_chain(run,dev,seed,base)
            for split in ("train","dev"):
                # Compare actual logits independently of seed/weight tags.
                observed=[]
                for seed in SEEDS:
                    loc=run/str(seed)/"scores"/split
                    observed.append(digest([load(q)["rotations_sha256"] for q in sorted(loc.glob("*.json"))]))
                check(len(set(observed))==len(SEEDS),"Identical cross-seed logits")
                immutable(run/(split+"_score_identities.json"),dict(zip(map(str,SEEDS),observed,strict=True)))
            step="grade_all";status("running")
            analysis.final_report(run)
            step="unittest";status("running")
            with (run/"final_unittest.log").open("w") as out:
                subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],check=True,stdout=out,stderr=subprocess.STDOUT)
            status("complete")
        except Exception as e:
            atom(run/"status.json",dict(status="stopped",stage=step,error=repr(e),utc=now(),host=platform.node()))
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","smoke","run","worker"])
    p.add_argument("run",type=Path)
    p.add_argument("views",type=Path)
    p.add_argument("--upstream",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--split",choices=["train","dev"])
    a=p.parse_args(); run=a.run.resolve();run.mkdir(parents=True,exist_ok=True);views=a.views.resolve()
    if a.stage in ("prepare","smoke"):
        with exclusive(run):
            (prepare if a.stage=="prepare" else cpu_smoke)(run,views)
    else:
        if a.upstream is None: p.error("--upstream is required")
        if a.stage=="worker":
            if a.seed is None or a.split is None: p.error("internal scorer requires --seed and --split")
            worker(run,views,a.upstream.resolve(),a.seed,a.split)
        else:
            controller(run,views,a.upstream.resolve())


if __name__=="__main__":
    main()
