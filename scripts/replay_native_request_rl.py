"""Verify learned tool dispatch from original-view scores and lazy real tool receipts.

Run with a completed native_request_bandit run. Reconstructs the primary policy on
all dev questions without labels or stored parent answers. Reads the cached tool
observation only behind the request callback. Writes a separate deployment audit.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import native_local_request_rl as local
import sys

import run_native_joint_evidence as joint
from native_request_bandit import PARENT, features, dispatch, compatible, text_body
from native_chain_scores import SEEDS, check, load, sha
from mirrorframe.native_gain_gate import Policy, rotations, public_raw_choice
from eval_native_gain_gate import immutable
from native_semantic_evidence import observation


def replay(out):
    dev = joint.public_rows(joint.OLD, "dev")
    @lru_cache(maxsize=1)
    def geometry():
        return joint.joint.evidence_map(joint.DEV_PUBLIC/"public_evidence.json",dev,"dev",
                load(PARENT/"study_freeze.json")["assets"]["development_public_sha256"])
    is_local = "ks" in load(out/"protocol.json")
    totals = {}
    for seed in SEEDS:
        packet = load(out/f"policy_{seed}.json")
        expected = out/f"blind_{seed}.json"
        check(sha(expected)==load(out/"seal.json")[str(seed)], "Prediction seal")
        baseline = Policy.from_dict(load(joint.OLD/str(seed)/"policy.json"))
        scores = joint.score_rows(joint.OLD,"dev",dev,seed)
        requests = added = skipped = 0
        states=[]
        for item, values in zip(dev,scores,strict=True):
            raw = rotations([v["direct"] for v in values])
            direct = public_raw_choice(raw,[text_body(o) for o in item["options"]])
            pre = baseline.pre is not None and baseline.post is not None and raw.pred >= 0 and baseline.pre.probability(raw.features) > .5
            prior = bool(pre or compatible(item) or joint.joint.eligible(item))
            states.append((features(raw,prior,item),prior,direct))
        if is_local:
            bank_path=out/f"bank_{seed}.npz"
            check(sha(bank_path)==packet["bank"], "Local bank identity")
            with np.load(bank_path) as bank:
                nearest=local.neighbors(local.encode(dev,states,packet["vocab"]),bank["bank"],
                                        [i["source_group"] for i in dev],bank["groups"])
                cfg=packet["arms"]["RL"]["best"]
                probabilities=local.probabilities(bank["gains"][nearest[:,:cfg["k"]]],
                        np.array([s[1] for s in states]),cfg["beta"],"RL")
        for idx,(item, values, old, state) in enumerate(zip(dev,scores,load(expected),states,strict=True)):
            x,prior,direct=state
            events = []
            def call_tool():
                events.append(item["id"])
                # Bind the returned observation bytes and the rendered image to this input.
                observation(item)
                q = joint.old.question(item,values)
                if prior:
                    parent = joint.old.decisions([item],[q],baseline)[0]
                    extra = geometry()[item["id"]] if joint.joint.eligible(item) else None
                    return joint.joint.enhance(item,parent,values,extra)["agent"]
                return q.marked_choice
            if is_local:
                probability=probabilities[idx]
                request=bool(probability>.5)
                result=dict(request=request,answer=call_tool() if request else direct)
                check(abs(probability-old["RL"]["probability"])<1e-10,"Probability mismatch")
            else:
                result = dispatch(packet["weights"]["RL"],x,prior,direct,call_tool)
            check(item["id"]==old["id"] and prior==old["prior"] and
                  result["answer"]==old["RL"]["answer"] and result["request"]==old["RL"]["request"] and
                  len(events)==int(result["request"]),"Runtime replay mismatch")
            requests += len(events)
            added += int(not prior and bool(events))
            skipped += int(prior and not events)
        totals[seed]=dict(n=len(dev),tool_dispatches=requests,added=added,suppressed=skipped)
        print(seed,totals[seed],flush=True)
    immutable(out/"dispatch_audit.json",dict(seeds=totals,mode="CPU, frozen real observation replay; no new API or GPU inference"))


if __name__=="__main__":
    replay(Path(sys.argv[1]))
