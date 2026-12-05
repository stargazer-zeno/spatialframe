"""Train a contextual bandit to use marked-view answers on existing RL tool calls.

Run with a fresh NAS output directory. Compare pre-call and conditional post-call
features by leave-source-out training scores. Select one common configuration
for each objective; seal development and official predictions before scoring.
"""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import native_local_request_rl as local
import native_request_bandit as base
import native_request_official as official
from native_request_epochs import PREVIOUS, packet, start
from mirrorframe.io import read_jsonl

load,save,sha,check=base.load,base.immutable,base.sha,base.check
MODES=("pre","post")
ARMS=("RL","CE")
CONFIGS=list(product(MODES,(12,36,80),(.03,.12)))
PARTS=("ear","eye","arm","foot","hand","leg","knee","ankle","shoulder","elbow","wrist")


def read_views(items,seed,split,hashes):
    if split!="official":
        for values in base.joint.score_rows(base.joint.OLD,split,items,seed):
            yield [r["direct"] for r in values],[r["marked"] for r in values]
        return
    ref=official.TEST/f"pred_{seed}.json"
    check(sha(ref)==hashes[ref],"Original official model binding")
    weight=load(ref)["adapter_sha256"]
    for i in items:
        def read(kind):
            name="inputs.json" if kind=="raw" else "items.json"
            r=load(official.TEST/str(seed)/kind/(i["id"]+".json"))
            check((r["id"],r["source"],r["weight"])==(i["id"],hashes[official.TEST/name],weight),"Cache mismatch")
            return r["scores"]
        raw=read("raw")
        yield raw,read("marked") if i["observation"] else raw


def inputs(items,seed,split,hashes):
    ck,bank=packet(seed,hashes)
    if split=="train":
        path=base.PARENT/str(seed)/"train_features.json"
        check(sha(path)==load(Path("reports/native_joint_evidence_v1")/str(seed)/"chain_freeze.json")["train_features"],"Training trace")
        priorrows=load(path)
    elif split=="dev":
        path=official.TRAIN/f"blind_{seed}.json"
        check(sha(path)==hashes[path],"Dev trace")
        priorrows=load(path)
    else:
        path=PREVIOUS/f"pred_{seed}.json"
        check(sha(path)==load(PREVIOUS/"seal.json")[str(seed)],"Official trace")
        priorrows=load(path)
    pre=[]; post=[]; states=[]; rows=[]
    for i,parent,(rv,mv) in zip(items,priorrows,read_views(items,seed,split,hashes),strict=True):
        names=[base.text_body(o) for o in i["options"]]
        raw=base.rotations(rv); direct=base.public_raw_choice(raw,names)
        mark=base.rotations(mv); marked=base.public_raw_choice(mark,names)
        check(i["id"]==parent["id"] and direct==parent["direct"],"Direct replay")
        if split=="train":
            prior=parent["request"]; standard=parent["agent"] if prior else marked
        elif split=="dev":
            prior=parent["prior"]; standard=parent["forced"]
        else:
            prior=parent["actions"]["Agent"];standard=parent["answers"]["Agent"] if prior else marked
        agent=standard if prior else direct
        states.append((base.features(raw,prior,i),prior,direct))
        pre.append([*raw.features, float(prior),float(i["category"]=="human"),len(names)/4,
                    *[float(i["part"]==p) for p in PARTS]])
        post.append([*mark.features,raw.probs[marked]-raw.probs[standard],
                     mark.probs[marked]-mark.probs[standard],float(standard==direct),float(marked==direct)])
        rows.append(dict(id=i["id"],category=i["category"],group=i["source_group"],prior=prior,agent=agent,
                         direct=direct,standard=standard,marked=marked,available=bool(i["observation"])))
    x=local.encode(items,states,ck["vocab"])
    groups=np.array([r["group"] for r in rows])
    if split=="train":
        check(np.allclose(x,bank['bank']) and np.array_equal(groups,bank['groups']),"Bank identity")
    else:
        check(not set(groups)&set(bank['groups']),"Source overlap")
    call=start(x,groups,bank,ck["arms"]["RL"]["best"])>0
    bank.close()
    for r,c,p in zip(rows,call,priorrows):
        r["call"]=bool(c);r["old"]=r["standard"] if c else r["direct"]
        if split!="train":
            saved=(p["RL"]["request"],p["RL"]["answer"]) if split=="dev" else (p["actions"]["RL"],p["answers"]["RL"])
            check((bool(c),r["old"])==saved,"Frozen RL request replay")
    # Post features only enter the conditional disagreement model. The requester
    # and the pre model see none of the scores from the marked view.
    a=np.column_stack([x*.65,np.array(pre)])
    b=np.column_stack([a,np.array(post)*1.5])
    return rows,{k:v/np.linalg.norm(v,axis=1,keepdims=True) for k,v in zip(MODES,(a,b))}


def decisions(mode,x,rows,bank,groups,gains,configs):
    use=np.array([r["call"] for r in rows])
    if mode=="post":
        use &= [r["available"] and r["standard"]!=r["marked"] for r in rows]
    qgroups=np.array([r["group"] for r in rows])
    near=local.neighbors(x[use],bank,qgroups[use],groups)
    for arm,k,beta in configs:
        action=np.zeros(len(rows),dtype=bool)
        action[use]=local.probabilities(gains[near[:,:k]],np.zeros(use.sum(),dtype=bool),beta,arm)>.5
        yield arm,k,beta,action


def policy_answers(rows,use):
    return np.array([r["marked"] if a else r["old"] for r,a in zip(rows,use,strict=True)])


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    hashes=official.frozen_assets()
    save(out/"protocol.json",dict(code=sha(__file__),base="02224e67",configs=CONFIGS,objective="RL vs frozen pre-call RL",
        selection="shared across seeds: maximum source-excluded training correct, fewer alternative reads, pre model, larger k, larger beta",
        threshold=.5,official="one frozen candidate per arm; all 1107; no test-based tuning",
        default="frozen Agent readout on old calls or marked choice on added calls; no-call always uses original direct choice"))
    train=base.joint.public_rows(base.joint.OLD,"train")
    y=base.targets("train",train)
    candidates={arm:{cfg:[0,0] for cfg in CONFIGS} for arm in ARMS}
    headroom={}
    for seed in base.SEEDS:
        print(seed,"training",flush=True)
        rows,x=inputs(train,seed,"train",hashes)
        gains=np.array([int(r["marked"]==t)-int(r["standard"]==t) for r,t in zip(rows,y)])
        groups=np.array([r["group"] for r in rows])
        ask=np.array([r["call"] for r in rows])
        headroom[seed]=dict(requested=int(sum(ask)),could_fix=int(sum(ask&(gains>0))),could_harm=int(sum(ask&(gains<0))))
        for mode in MODES:
            pool=np.ones(len(rows),dtype=bool) if mode=="pre" else np.array([r["available"] and r["standard"]!=r["marked"] for r in rows])
            bank=out/f"{seed}_{mode}.npz"
            np.savez_compressed(bank,x=x[mode][pool],groups=groups[pool],gains=gains[pool])
            configs=[(arm,k,b) for m,k,b in CONFIGS if m==mode for arm in ARMS]
            for arm,k,b,act in decisions(mode,x[mode],rows,x[mode][pool],groups[pool],gains[pool],configs):
                record=candidates[arm][mode,k,b]
                record[0]+=int(sum(policy_answers(rows,act)==y));record[1]+=int(sum(act))
    selection={}
    for arm,table in candidates.items():
        selection[arm]=max(CONFIGS,key=lambda c:(table[c][0],-table[c][1],c[0]=="pre",c[1],c[2]))
    save(out/"freeze.json",dict(selection=selection,room=headroom,candidates={a:[(c,*v) for c,v in t.items()] for a,t in candidates.items()},
         banks={f.name:sha(f) for f in out.glob("*.npz")}))
    for split in ("dev","official"):
        if split=="dev":
            items=base.joint.public_rows(base.joint.OLD,split)
        else:
            check(sha(official.TEST/"items.json")==hashes[official.TEST/"items.json"],"Official manifest")
            items=load(official.TEST/"items.json")
        frozen=load(out/"freeze.json")
        for seed in base.SEEDS:
            print(seed,split,flush=True)
            rows,x=inputs(items,seed,split,hashes)
            for arm,(mode,k,b) in frozen["selection"].items():
                path=out/f"{seed}_{mode}.npz"
                check(sha(path)==frozen["banks"][path.name],"Readout bank")
                with np.load(path) as z:
                    _,_,_,act=next(decisions(mode,x[mode],rows,z["x"],z["groups"],z["gains"],[(arm,k,b)]))
                for r,action,answer in zip(rows,act,policy_answers(rows,act),strict=True):
                    r[arm]=int(answer);r[arm+"_switch"]=bool(action)
                    check(r["call"] or (not action and answer==r["direct"]),"Skipped question consumed evidence")
            save(out/f"{split}_{seed}.json",rows)
        save(out/f"{split}_seal.json",{s:sha(out/f"{split}_{s}.json") for s in base.SEEDS})
        if split=="dev":
            y=base.targets("dev",items)
        else:
            check(sha(official.GOLD)==hashes[official.GOLD],"Gold hash")
            gold={r["id"]:"ABCD".index(r["answer"]) for r in read_jsonl(official.GOLD)}
            check(set(gold)=={i["id"] for i in items} and len(items)==1107,"Official IDs")
            y=np.array([gold[i["id"]] for i in items])
        stats={};diffs={}
        for s in base.SEEDS:
            path=out/f"{split}_{s}.json"
            check(sha(path)==load(out/f"{split}_seal.json")[str(s)],"Seal mismatch")
            rows=load(path);check([r["id"] for r in rows]==[i["id"] for i in items],"Order")
            hits={a:np.array([r[a] for r in rows])==y for a in ("agent","old",*ARMS)}
            delta=hits["RL"].astype(int)-hits["old"]
            stats[s]=dict(n=len(rows),calls=sum(r["call"] for r in rows),agent_calls=sum(r["prior"] for r in rows),
                          correct={a:int(sum(h)) for a,h in hits.items()},switch=sum(r["RL_switch"] for r in rows),
                          fixed=int(sum(delta>0)),harmed=int(sum(delta<0)),
                          by_domain={d:int(sum(v for r,v in zip(rows,delta) if r["category"]==d)) for d in ("human","animal")})
            for prior in ("old","agent","CE"):
                diffs.setdefault("RL-"+prior,[]).append(hits["RL"].astype(int)-hits[prior])
        save(out/f"{split}_metrics.json",dict(seeds=stats,paired=base._bootstrap(items,{k:np.mean(d,axis=0) for k,d in diffs.items()})))


if __name__=="__main__":
    run(Path(sys.argv[1]))
