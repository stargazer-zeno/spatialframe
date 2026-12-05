"""Prepare frozen public views, initial actions and isolated training rewards for interactive GRPO.

Run with the new run directory. Reads the accepted native train/dev releases and writes
public manifests, training-only answers, strong path decisions, and the protocol.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import native_request_bandit as base

SFT = base.joint.MAIN / "unified_loop_20261124T060052Z_pengxingchen-91/balanced/adapter"
WEIGHT = "3d291dc0138e964d67b8c251ed8045e391da6d0e674a980668a60e89a6e770e4"
CHAINS = {20261205: 20261125, 20261206: 20261126, 20261207: 20261127}


def put(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def prepare(run):
    assert base.sha(SFT/"adapter_model.safetensors") == WEIGHT
    manifest = {}
    groups = {}
    for split in ("train", "dev"):
        items = base.joint.public_rows(base.joint.OLD, split)
        groups[split] = {k:{r[k] for r in items} for k in ("id","source_group","image_sha256")}
        files = {split+".json":items}
        for seed, upstream in CHAINS.items():
            states=base.data(split, upstream, items)
            parent=base.load(base.PARENT/str(upstream)/("train_features.json" if split=="train" else "dev_predictions.json"))
            actions={}
            for r, (_, request, direct, ask), old in zip(items,states,parent,strict=True):
                assert old["id"]==r["id"] and old["request"]==request and old["agent"]==(ask if request else direct)
                assert all(0<=x<len(r["options"]) for x in (direct,ask))
                actions[r["id"]]=[int(request),int(direct),int(ask)]
            files[f"{split}_{seed}.json"]=actions
        if split=="train":
            answers=base.targets("train", items)
            files["supervision.json"]={x["id"]:int(y) for x,y in zip(items,answers,strict=True)}
        for name,obj in files.items():
            put(run/name,obj)
            manifest[name]=base.sha(run/name)
    assert all(groups["train"][k].isdisjoint(groups["dev"][k]) for k in groups["train"])
    put(run/"protocol.json",dict(files=manifest, languagesft=WEIGHT, base=base.load(Path("reports/native_sft_val_v1/protocol.json"))["base"], chains=CHAINS, group=8, batch=4, passes=2, temperature=.8, clip=.2,beta=.02,lr=3e-6,warmup=8,epochs=1, reward="correct * (1 + 0.10 * selected_frozen_path_alone_correct)", smoke_seed=20261209, grader="original option exact match, all questions", source={n:base.sha(Path("scripts")/n) for n in ("interactive_grpo_data.py","native_request_bandit.py","native_answer_rl.py","unified_native_sft.py")}))
    print("Prepared",manifest,flush=True)


if __name__=="__main__":
    prepare(Path(sys.argv[1]))
