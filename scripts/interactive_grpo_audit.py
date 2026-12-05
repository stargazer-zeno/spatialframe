"""Independently recount trajectory rewards, matched exposures and checkpoint updates.

Usage: interactive_grpo_audit.py RUN smoke|full. Writes an auditable summary and
binds final matched weights before any official evaluation access.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file
import torch
from interactive_grpo_train import CHAINS,SFT,WEIGHT,base,chosen_rows,put
from verify_interactive_grpo_sampling import check_seed


def audit(run,smoke):
    protocol=base.load(run/"protocol.json")
    assert base.sha(SFT/"adapter_model.safetensors")==WEIGHT
    initial=load_file(SFT/"adapter_model.safetensors")
    gold=base.load(run/"supervision.json")
    items=base.load(run/"train.json")
    seeds=[20261205] if smoke else list(CHAINS)
    results={}
    sampling={}
    for seed in seeds:
        rows=chosen_rows(items,seed,smoke)
        path=run/(("smoke_" if smoke else "")+str(seed))
        total=0
        correct=0
        mixed_reward=mixed_move=both=mixed_correct=shaping_only=0
        first_ratio_error=0.
        second_ratio_error=0.
        route_signal=answer_signal=0
        cost={}
        defaults=base.load(run/f"train_{seed}.json")
        for b in range(math.ceil(len(rows)/4)):
            pair=[base.load(path/arm/"steps"/f"{b:04}.json") for arm in ("grpo","ce")]
            trace=pair[0]["trace"]
            assert trace==pair[1]["trace"] and len(trace)==len(rows[b*4:b*4+4])
            for batch in pair:
                assert len(batch["updates"])==2 and all(v["lr"]>0 and math.isfinite(v["norm"]) for v in batch["updates"])
            first_ratio_error=max(first_ratio_error,max(v["ratio_error"] for v in pair[0]["updates"][0]["stats"]))
            second_ratio_error=max(second_ratio_error,max(v["ratio_error"] for v in pair[0]["updates"][1]["stats"]))
            for x,t in zip(rows[b*4:b*4+4],trace,strict=True):
                assert x["id"]==t["id"] and t["init"]==defaults[t["id"]]
                y=gold[t["id"]]
                moves=np.asarray(t["moves"])
                picks=np.asarray(t["picks"])
                assert moves.shape==picks.shape==(8,) and np.isin(moves,[0,1]).all() and ((0<=picks)&(picks<len(x["options"]))).all()
                direct,asked=t["init"][1:]
                hit=picks==y
                bonus=((direct==y)!=(asked==y)) & (np.where(moves,asked,direct)==y)
                rewards=hit*(1+0.1*bonus)
                advantages=(rewards-rewards.mean())/(rewards.std()+1e-6)
                assert np.array_equal(hit,t["correct"]) and np.allclose(rewards,t["rewards"]) and np.allclose(advantages,t["advantages"])
                assert np.isfinite(t["old"]).all() and (np.asarray(t["old"])<=1e-6).all()
                route_signal+=int(abs(advantages[moves==1].sum())>1e-5)
                answer_signal+=int(any(len(set(picks[moves==m]))>1 and np.ptp(advantages[moves==m])>0 for m in set(moves)))
                mr=np.ptp(rewards)>0
                mm=np.ptp(moves)>0
                mixed_reward+=int(mr)
                mixed_correct+=int(len(set(hit))>1)
                shaping_only+=int(mr and len(set(hit))==1)
                mixed_move+=int(mm)
                both+=int(mr and mm)
                total+=8
                correct+=int(hit.sum())
        for arm in ("grpo","ce"):
            folder=path/arm
            info=base.load(folder/"done.json")
            assert info["updates"]==2*math.ceil(len(rows)/4) and info["questions"]==len(rows)
            assert info["weight"]==base.sha(folder/"adapter/adapter_model.safetensors")
            checkpoint=load_file(folder/"adapter/adapter_model.safetensors")
            resume=torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
            assert resume["batch"]==math.ceil(len(rows)/4) and resume["binding"]==info["binding"]
            assert checkpoint.keys()==initial.keys()
            delta=0.
            for k,v in checkpoint.items():
                key=k.replace(".weight",".default.weight")
                assert torch.equal(v,resume["weights"][key])
                delta=max(delta,float((v-initial[k]).abs().max()))
            assert delta>0 and math.isclose(delta,info["max_change"])
            cost[arm]=info
        assert total==len(rows)*8
        results[seed]=dict(trajectories=total,correct=correct,mixed_rewards=mixed_reward,mixed_routes=mixed_move,
            both=both,mixed_correct=mixed_correct,shaping_only=shaping_only,
            nonzero_route_advantage=route_signal,mixed_answer_advantage=answer_signal,
            old_first_pass_max_error=first_ratio_error,old_second_pass_max_error=second_ratio_error,arms=cost)
        sampling[seed]=check_seed(run,path/"grpo",protocol["smoke_seed"] if smoke else seed)
    if smoke:
        recovery=base.load(run/"smoke_interruption.json") if (run/"smoke_interruption.json").exists() else None
        if recovery is not None:
            previous=run/"smoke_20261205/grpo/steps"/f"{recovery['batch']-1:04}.json"
            assert base.sha(previous)==recovery["last_step_sha256"] and 0<recovery["batch"]<8
    put(run/("smoke_verified.json" if smoke else "training_freeze.json"),dict(protocol=base.sha(run/"protocol.json"),results=results))
    put(run/"sampling_replay"/("smoke.json" if smoke else "full.json"),dict(protocol=base.sha(run/"protocol.json"),seeds=sampling))
    print(json.dumps(results),flush=True)


if __name__=="__main__":
    audit(Path(sys.argv[1]),sys.argv[2]=="smoke")
