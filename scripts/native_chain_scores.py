"""Bind the public inputs and score all original and marked rotations with each new SFT.

Used by run_native_chain_replication.py. Image/observation assets are immutable historical
inputs. No model scores are copied. The upstream training controller must have frozen all
three complete, distinct adapters before this module loads a model.
"""
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from eval_native_gain_gate import immutable
from native_answer_rl import forward
from score_native_gain_gate import N, REV, SFT, by_id, check, digest, load, logits, rotations, sha, stream

SEEDS = (20261125, 20261126, 20261127)
FIELDS = ("id", "source_group", "image", "question", "options", "category", "part", "route", "image_sha256",
          "observation", "marked_sha256", "crop", "failure", "tool_record", "tool_record_sha256")
VIEWS_HASH = "1682efdf445c275b0c22f7a2e48974d4b4c8bea7388f6bf4b9109d9aac1c3a85"
BASE_REPORT = Path("reports/native_sft_val_v1")
TRAIN = Path("data/annotations/native_final_review_v2")
DEV = Path("data/annotations/native_official_v3")


def public_inputs(views, split):
    check(split in N, "Unregistered split")
    check(sha(views/"protocol.json") == VIEWS_HASH, "Wrong visual asset release")
    inventory = views/(split+"_input.json")
    check(sha(inventory) == load(views/"protocol.json")["source_sha"][split], "Changed inventory")
    # Historical inventories also store the old SFT's two logits. Discard these at the input boundary.
    records = [{k:r[k] for k in FIELDS} for r in load(inventory)]
    public = by_id(stream(TRAIN/"train_inputs.jsonl" if split == "train" else DEV/"val_inputs.jsonl"))
    check(len(records) == len(public) == N[split] and by_id(records).keys() == public.keys(), "Wrong IDs")
    for r in records:
        check(all(r[k] == public[r["id"]][k] for k in ("id","question","options","image")), "Public identity")
    return records


def lora_identity(path):
    config=load(path)
    modules=config["target_modules"]
    check(isinstance(modules,list) and len(set(modules))==len(modules),"Expected distinct named LoRA target modules")
    return digest(dict(config,target_modules=sorted(modules)))


def freeze_adapters(upstream):
    state = load(upstream/"status.json")
    check((state["status"],state["stage"]) == ("complete","three_upstream_adapters"), "Upstream still incomplete")
    binding = load(upstream/"binding.json")
    frozen = load(upstream/"freeze.json")
    check(frozen["seeds"] == list(SEEDS) and [r["seed"] for r in frozen["adapters"]] == list(SEEDS), "Frozen seed set")
    check(frozen["binding"] == sha(upstream/"binding.json") and binding["revision"] == REV, "Unknown training release")
    check(binding["training_only"] is True and binding["seeds"] == list(SEEDS), "Upstream scope")
    for name, identity in binding["dataset"].items():
        check(sha(TRAIN/name) == identity, "Upstream training dataset mismatch")
    base = Path(binding["model"])
    check(sha(base/".spatialframe-download.json") == binding["base_receipt"], "Base model identity")
    check(load(base/".spatialframe-download.json")["resolved_revision"] == REV, "Different base revision")
    reference = Path(binding["historical_protocol"])
    cfg = reference.parent/"adapter/adapter_config.json"
    check(sha(reference) == binding["historical_protocol_sha256"] and
          sha(cfg) == "284172fa24749abaeefd06e4d406111caf58885a1290aa5c4e3186470ca8d12d",
          "Historical LoRA configuration changed")
    expected_config = lora_identity(cfg)
    adapters = []
    for a in frozen["adapters"]:
        root = upstream/str(a["seed"])
        path = (root/"adapter/adapter_model.safetensors").resolve()
        check(path == Path(a["adapter"]) and sha(path) == a["sha256"] != SFT, "Old or wrong adapter")
        check(sha(root/"protocol.json") == a["protocol_sha256"] and sha(root/"steps.jsonl") == a["steps_sha256"], "Training receipt")
        config=path.parent/"adapter_config.json"
        check(lora_identity(config)==expected_config,"Different PEFT inference configuration")
        adapters.append(dict(a,adapter_config_sha256=sha(config),inference_config=expected_config))
        p = load(root/"protocol.json")
        check(p["seed"] == a["seed"] and p["order_sha256"] == a["order"] and p["model"] == str(base), "Wrong seed/parent")
        check(p["dataset"] == binding["dataset"] and p["max_pixels"] == 262144 and
              a["smoke"] is False and a["samples"] == 2247 and a["steps"] == 281, "Incomplete or incompatible SFT")
    check(len({a["sha256"] for a in frozen["adapters"]}) == len({a["order"] for a in frozen["adapters"]}) == 3,
          "Repeated upstream weight or training order")
    return dict(upstream=str(upstream), freeze_sha256=sha(upstream/"freeze.json"), base=str(base),
                base_receipt=binding["base_receipt"], adapters=adapters)


def readout_binding(views):
    """Bind the native option scorer to the historic BASE/SFT template and real original-order replay."""
    archive=load(views/"protocol.json")
    protocol=load(BASE_REPORT/"protocol.json")
    names=("scripts/native_answer_rl.py","scripts/eval_native_sft_v1.py")
    hashes={}
    for name in names:
        entries=[v for k,v in archive["bindings"].items() if k.endswith("/"+name)]
        check(entries==[sha(name)],"Historical/current answer interface mismatch")
        hashes[name]=entries[0]
    check(hashes[names[1]]==protocol["runner_sha256"] and protocol["max_pixels"]==262144 and
          protocol["token_ids"]==[[32],[33],[34],[35]],"BASE option interface mismatch")
    replay_file=views/"smoke/dev_replay.json"
    replay=load(replay_file)
    check(replay["binding"]==VIEWS_HASH and replay["split"]=="dev" and replay["identical_argmax"] is True and
          replay["probes"]==4 and len(replay["individual_deltas"])==4 and
          all(x=={"direct":0.0} for x in replay["individual_deltas"].values()),"Missing true original-view score replay")
    return dict(original_order_scorers=hashes,processor=protocol["base"],max_pixels=protocol["max_pixels"],
                original_order_sft_replay_sha256=sha(replay_file),direct_replays=4,
                base_predictions_sha256=sha(BASE_REPORT/"base.jsonl"),base_protocol_sha256=sha(BASE_REPORT/"protocol.json"))


def base_predictions(dev, base):
    """Reuse only the original-order BASE raw scores; no evaluation label file is opened."""
    p = load(BASE_REPORT/"protocol.json")
    released = load(TRAIN/"manifest.json")
    check(p["base"] == base and p["max_pixels"] == 262144 and p["token_ids"] == [[32],[33],[34],[35]], "Base readout")
    check(sha("scripts/eval_native_sft_v1.py") == p["runner_sha256"], "Historical base scorer changed")
    check(sha(DEV/"val_inputs.jsonl") == released["evaluation"]["val_inputs.jsonl"] == p["evaluation"]["val_inputs.jsonl"], "Different base inputs")
    path = BASE_REPORT/"base.jsonl"
    blob = subprocess.check_output(["git","hash-object",str(path)], text=True).strip()
    check(blob == "bbf3e454c07eabdd35f6a30e645d443cc7eabbff", "Changed archived BASE answers")
    saved = by_id(stream(path))
    check(saved.keys() == by_id(dev).keys(), "BASE denominator")
    outputs = {}
    for row in dev:
        old = saved[row["id"]]
        values = logits(old["logits"],len(row["options"]))
        idx = int(np.argmax(values))
        check(old["prediction"] == "ABCD"[idx] and old["option"] == row["options"][idx] and old["shift"] == 0, "BASE readout mismatch")
        outputs[row["id"]] = idx
    return outputs


def validated_pixels(item):
    check(sha(item["image"]) == item["image_sha256"] and sha(item["tool_record"]) == item["tool_record_sha256"], "Changed raw/observation")
    if item["observation"]:
        check(sha(item["observation"]) == item["marked_sha256"], "Changed marked image")


def score_item(item, predict):
    values = []
    for shift, order, options in rotations(item["options"]):
        row = dict(image=item["image"], question=item["question"], options=options)
        raw = logits(predict(row), len(options))
        marked = logits(predict(dict(row, image=item["observation"], crop=item["crop"])),len(options)) if item["observation"] else raw
        values.append(dict(shift=shift,original_slot=order,direct=raw,marked=marked))
    return values


def scores_checked(record, item, binding):
    check(record["binding"] == binding and record["item_sha256"] == digest(item) and record["id"] == item["id"], "Mixed scores")
    values = record["rotations"]
    check(record["rotations_sha256"] == digest(values) and len(values) == len(item["options"]), "Incomplete score axes")
    for value,(shift, order, _) in zip(values, rotations(item["options"]), strict=True):
        check(value["shift"] == shift and value["original_slot"] == order, "Option order mismatch")
        for field in ("direct", "marked"):
            logits(value[field], len(order))
        check(item["observation"] or value["marked"] == value["direct"], "Invalid fallback")
    check(record["physical_raw"] == len(values) and record["physical_marked"] == len(values)*bool(item["observation"]), "Forward count")
    return values


def load_new_model(base, adapter):
    from mirrorframe.overlay_diagnostic import free_gpus
    idle, _ = free_gpus()
    busy = set(subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True).splitlines())
    chosen = next((uuid for _,uuid in idle if uuid not in busy), None)
    check(chosen is not None, "No idle GPU; no process is waiting")
    os.environ["CUDA_VISIBLE_DEVICES"] = chosen
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(base,local_files_only=True)
    proc.image_processor.max_pixels = 262144
    proc.image_processor.size["longest_edge"] = 262144
    check([proc.tokenizer.encode(c,add_special_tokens=False) for c in "ABCD"] == [[32],[33],[34],[35]], "Wrong processor")
    model = AutoModelForImageTextToText.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16,
                                                        device_map={"":0},attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model,adapter,is_trainable=False)
    model.eval()
    return model, proc, chosen


def score_split(out, split, items, protocol, seed):
    binding = digest(dict(protocol=sha(out/"protocol.json"),seed=seed,split=split))
    adapter = next(a for a in protocol["weights"]["adapters"] if a["seed"] == seed)
    folder = out/str(seed)/"scores"/split
    folder.mkdir(parents=True,exist_ok=True)
    missing = [r for r in items if not (folder/(r["id"]+".json")).exists()]
    start = time.monotonic()
    if missing:
        checkpoint=Path(adapter["adapter"])
        check(sha(checkpoint)==adapter["sha256"] and
              sha(checkpoint.parent/"adapter_config.json")==adapter["adapter_config_sha256"],"Adapter changed before loading")
        model,proc,gpu = load_new_model(protocol["weights"]["base"],Path(adapter["adapter"]).parent)
        import torch
        with torch.inference_mode():
            for r in missing:
                validated_pixels(r)
                values = score_item(r,lambda x:forward(model,proc,x).tolist())
                rec = dict(id=r["id"],binding=binding,item_sha256=digest(r),rotations=values,
                           rotations_sha256=digest(values),physical_raw=len(values),physical_marked=len(values)*bool(r["observation"]))
                scores_checked(rec,r,binding)
                immutable(folder/(r["id"]+".json"),rec)
        print(dict(split=split, seed=seed, gpu=gpu, computed=len(missing), seconds=time.monotonic()-start),flush=True)
    check({p.stem for p in folder.glob("*.json")} == {r["id"] for r in items}, "Score directory contains unexpected questions")
    scores = []
    for item in items:
        row = load(folder/(item["id"]+".json"))
        scores_checked(row,item,binding)
        scores.append(row)
    immutable(folder.parent/(split+"_freeze.json"),dict(binding=binding,sha256=digest(scores),
              original_forwards=sum(r["physical_raw"] for r in scores),marked_forwards=sum(r["physical_marked"] for r in scores),
              questions=len(scores)))
