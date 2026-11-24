"""Fit and replay shared answer policies after a real visual-tool decision.

Run from the task checkout with RUN UPSTREAM and smoke, train, or dev. UPSTREAM
is the frozen native gain-gate scoring run. Inputs are its bound raw/marked
scores and actual task tool records. Per-step training traces, six immutable
heads, and a label-free development prediction file go in RUN.
"""

import argparse
import gzip
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from mirrorframe import native_gain_gate as gate
from mirrorframe import native_outcome_bandit as bandit
import native_semantic_evidence as evidence
from mirrorframe.pipeline_full import exclusive
import eval_native_gain_gate as upstream_eval
import score_native_gain_gate as scoring


def read(path):
    return json.loads(path.read_bytes())


def same(actual, expected, message):
    if actual != expected:
        raise ValueError(message)


def protocol(upstream, pilot):
    gate_path=upstream/"gate"/("pilot" if pilot else "fit")/"policy.json"
    archive=read(gate_path)
    same(archive["code"],upstream_eval.code_identity(),"Upstream gate code changed")
    same(archive["score_protocol"],scoring.sha(upstream/"protocol.json"),"Wrong score cache")
    deps=[Path(x) for x in (__file__,bandit.__file__,evidence.__file__,gate.__file__,
          "scripts/native_human_pose_policy.py","src/mirrorframe/tool_recovery_v5.py","scripts/report_semantic_gain.py")]
    return dict(upstream=str(upstream),upstream_gate=scoring.sha(gate_path),upstream_scores=archive["score_protocol"],
                preregistration="556 dev only; frozen before this experiment's development outcomes",
                features=list(evidence.FEATURE_NAMES),seeds=list(bandit.SEEDS),
                code={p.name:scoring.sha(p) for p in deps},scope="real_training_smoke" if pilot else "full")


def records(upstream, split, pilot=False):
    qs,score_hash=upstream_eval.read_inputs(upstream,split,pilot)
    public=read(upstream/(split+"_input.json"))
    policy_file=upstream/"gate"/("pilot" if pilot else "fit")/"policy.json"
    rule=gate.Policy.from_dict(read(policy_file)["model"])
    order=list(range(len(public)))
    if pilot:
        order=np.random.default_rng(20260920).choice(len(public),64,replace=False).tolist()
    out=[]
    for i in order:
        q, item=qs[i],public[i]
        same(q.key,item["id"],"Mismatched score axis")
        fetched=[]

        def fetch():
            if not fetched:
                fetched.append((Path(item["tool_record"]).read_bytes(),q.marked))
            return fetched[0]

        visual=gate.predict_one(rule,q.direct,lambda:fetch()[1],raw_choice=q.raw_choice)
        node=evidence.decide(item,q.direct,visual.request,visual.accepted,fetch)
        same(len(fetched),int(node.request),"Observation accessed outside a requested call")
        same(visual.pred,node.v1_idx,"Pure visual comparator changed")
        base=np.asarray(node.base_logits,dtype=float).tolist()
        features=np.asarray(node.features,dtype=float).tolist()
        same(evidence.choose(base,item["options"]),node.parent_idx,"Residual initialization changed the parent")
        out.append(dict(id=q.key,source_group=q.group,n=q.choices,options=item["options"],single=q.single,
                        direct=q.raw_choice,visual_agent=visual.pred,geo_zero=node.geo_zero_idx,
                        parent=node.parent_idx,request=node.request,available=node.available,side=node.side,
                        source=node.source,strength=node.strength,base_logits=base,features=features))
    return out,score_hash


def write_trace(path,run_fit):
    """Preserve an interrupted file and verify a pre-existing trace on deterministic replay."""
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=".trace_",delete=False) as raw:
        temporary=Path(raw.name)
        with gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=4) as stream:
            def save(row):
                stream.write((json.dumps(row,allow_nan=False,separators=(",",":"))+"\n").encode())
            model,trace=run_fit(save)
        raw.flush()
        os.fsync(raw.fileno())
    if path.exists():
        same(scoring.sha(path),scoring.sha(temporary),"Interrupted trace differs on replay")
        temporary.unlink()
    else:
        temporary.rename(path)
    return model,trace


def replay(path,head,rows,gold,method,seed):
    """Independently reconstruct every minibatch and every recorded sampled reward."""
    order_seed,sample_seed=np.random.SeedSequence(seed).spawn(2)
    order_rng=np.random.default_rng(order_seed)
    draws=np.random.default_rng(sample_seed)
    previous=np.zeros(len(head.weights))
    labels=np.asarray(gold,dtype=int)
    counts={"steps":0,"samples":0,"rewarded":0}
    with gzip.open(path,"rt") as f:
        for _ in range(bandit.EPOCHS):
            seq=order_rng.permutation(len(rows))
            for start in range(0,len(seq),bandit.BATCH):
                rec=json.loads(next(f))
                ids=seq[start:start+bandit.BATCH]
                same(rec["rows"],ids.tolist(),"Training order changed")
                same(rec["weights_before"],previous.tolist(),"Weight transition changed")
                current=bandit.Head(head.scale,tuple(previous))
                probs=[current.probabilities(rows[j]["base_logits"],rows[j]["features"]) for j in ids]
                if not all(np.allclose(p,q,atol=1e-12,rtol=0) for p,q in zip(probs,rec["probabilities"],strict=True)):
                    raise ValueError("Recorded sampling probabilities do not match the saved weights")
                if method=="RL":
                    u=draws.random((len(ids),bandit.DRAWS))
                    for i,(j,p) in enumerate(zip(ids,probs,strict=True)):
                        cumulative=np.cumsum(rec["probabilities"][i])
                        cumulative[-1]=1.0
                        action=np.searchsorted(cumulative,u[i],side="right")
                        reward=action==labels[j]
                        same(rec["actions"][i],action.tolist(),"Sample replay mismatch")
                        same(rec["reward_bits"][i],reward.astype(int).tolist(),"Incorrect reward")
                        counts["samples"]+=len(action)
                        counts["rewarded"]+=int(reward.sum())
                previous=np.asarray(rec["weights_after"],dtype=float)
                counts["steps"]+=1
        if f.readline():
            raise ValueError("Unexpected trailing updates")
    same(previous.tolist(),list(head.weights),"Final weights differ from raw updates")
    return counts


def train(out,upstream,pilot):
    out.mkdir(parents=True,exist_ok=True)
    bound=protocol(upstream,pilot)
    upstream_eval.immutable(out/"protocol.json",bound)
    rows,cache=records(upstream,"train",pilot)
    counts={r["id"]:r["n"] for r in rows}
    if pilot:
        sizes={r["id"]:len(r["options"]) for r in read(upstream/"train_input.json")}
        gold=upstream_eval.labels("train",sizes)
    else:
        gold=upstream_eval.labels("train",counts)
    y=["ABCD".index(gold[r["id"]]["answer"]) for r in rows]
    bases=[r["base_logits"] for r in rows]
    features=[r["features"] for r in rows]
    upstream_eval.immutable(out/"train_inputs.json", rows)
    inputs_sha=scoring.sha(out/"train_inputs.json")
    dependencies=dict(train_inputs=inputs_sha,upstream_scores=cache,
                      gold=read(upstream_eval.TRAIN/"manifest.json")["outputs"]["train_gold.jsonl"],
                      protocol=scoring.sha(out/"protocol.json"))
    freeze={}
    for seed in (bandit.SEEDS[:1] if pilot else bandit.SEEDS):
        order_hash=None
        for method in ("RL","CE"):
            name=f"{method}_{seed}"
            folder=out/name
            folder.mkdir(exist_ok=True)
            receipt=folder/"head.json"
            raw=folder/"trace.jsonl.gz"
            if not receipt.exists():
                since=time.monotonic()
                def run_fit(save):
                    return bandit.fit(bases,features,y,method=method,seed=seed,on_step=save,keep_steps=False)
                head,trace=write_trace(raw,run_fit)
                upstream_eval.immutable(receipt,dict(model=head.to_dict(),training=trace.summary(),
                      inputs=dependencies,raw_sha256=scoring.sha(raw),fit_seconds=time.monotonic()-since))
            record=read(receipt)
            same(record["inputs"],dependencies,"Training input binding mismatch")
            same(record["raw_sha256"],scoring.sha(raw),"Training trace changed")
            head=bandit.Head.from_dict(record["model"])
            audit=replay(raw,head,rows,y,method,seed)
            cost=record["training"]
            same(audit["steps"],cost["updates"],"Incorrect update count")
            same(audit["samples"],cost["sampled_answers"],"Incorrect sample count")
            same(audit["rewarded"],cost["correct_samples"],"Incorrect sampled rewards")
            same(cost["initial_argmax_matches"],len(rows),"Wrong common parent")
            if cost["changed_updates"]<=0 or cost["final_weight_l2"]<=0:
                raise ValueError("No real parameter update")
            if order_hash is not None:
                same(cost["order_sha256"],order_hash,"RL and CE question order differs")
            order_hash=cost["order_sha256"]
            upstream_eval.immutable(folder/"replay.json",audit)
            freeze[name]=dict(head_sha256=scoring.sha(receipt),raw_sha256=record["raw_sha256"],
                              replay_sha256=scoring.sha(folder/"replay.json"))
            print(name,audit,flush=True)
    upstream_eval.immutable(out/"heads_freeze.json",dict(protocol=dependencies["protocol"],heads=freeze))


def dev(out,upstream):
    bound=protocol(upstream,False)
    same(read(out/"protocol.json"),bound,"Frozen evaluation dependencies changed")
    frozen=read(out/"heads_freeze.json")
    same(frozen["protocol"],scoring.sha(out/"protocol.json"),"Frozen policy mismatch")
    expected={f"{m}_{s}" for s in bandit.SEEDS for m in ("RL","CE")}
    same(set(frozen["heads"]),expected,"Incomplete paired seeds")
    heads={}
    for key,binding in frozen["heads"].items():
        file=out/key/"head.json"
        same(scoring.sha(file),binding["head_sha256"],"Modified answer head")
        heads[key]=bandit.Head.from_dict(read(file)["model"])
    rows,cache=records(upstream,"dev")
    public=[]
    for r in rows:
        x=np.array(r["features"])
        prior=np.zeros_like(x)
        for j,feature in enumerate(evidence.FEATURE_NAMES):
            if feature in ("option_left_vs_right","option_front_vs_hind"):
                prior[:,j]=x[:,j]
        prediction={k:v for k,v in r.items() if k not in ("options","base_logits","features")}
        for k,head in heads.items():
            prediction[k]=evidence.choose(head.logits(r["base_logits"],x),r["options"])
            prediction[k+"_prior"]=evidence.choose(head.logits(r["base_logits"],prior),r["options"])
        public.append(prediction)
    upstream_eval.immutable(out/"dev_predictions.json",public)
    upstream_eval.immutable(out/"dev_binding.json",dict(heads_sha256=scoring.sha(out/"heads_freeze.json"),
              predictions_sha256=scoring.sha(out/"dev_predictions.json"),scores=cache))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("upstream",type=Path)
    parser.add_argument("stage",choices=["smoke","train","dev"])
    args=parser.parse_args()
    run=args.run.resolve();upstream=args.upstream.resolve()
    run.mkdir(parents=True,exist_ok=True)
    with exclusive(run):
        if args.stage=="dev":
            dev(run,upstream)
        else:
            train(run/"smoke" if args.stage=="smoke" else run,upstream,args.stage=="smoke")
