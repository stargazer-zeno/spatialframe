"""Freeze, score, and resume two-view option-rotation caches without reading answer labels.

From the task checkout, with its Conda environment and scripts/src on the import path:
    python scripts/score_native_gain_gate.py RUN prepare
    python scripts/score_native_gain_gate.py RUN smoke
    python scripts/score_native_gain_gate.py RUN train
    python scripts/score_native_gain_gate.py RUN dev
    python scripts/score_native_gain_gate.py RUN verify
Use RUN all in place of train followed by dev to retain one loaded model across both.

Inputs are native train/dev images, precomputed SFT logits and audited Gemini observations.
Outputs are immutable per-item manifests and per-question scores keyed by protocol and view.
No API, labels, teacher decisions, official test questions, model training, or evaluation scoring.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

ROOT = Path.cwd().resolve()
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from annotation.native_official import rotated
from mirrorframe.pipeline_full import atom, exclusive
from native_answer_rl import INIT, bounds, forward
from unified_closed_loop_train import start_model

RUNS = Path("artifacts/runs")
TR = RUNS / "unified_traj_20261123T053423Z_pengxingchen-91"
DV = RUNS / "unified_sft_20261124T022451Z_pengxingchen-91/diagnostic"
TRAIN = Path("data/annotations/native_final_review_v2")
DEV = Path("data/annotations/native_official_v3")
BASE = Path("reports/native_sft_val_v1")
ARCHIVE = Path("reports/unified_agent_trajectories_v1/full")
SFT = "05e923c764fa0027bc39f9734f07c0b2803a1e377860fdc784780293877fb07c"
REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TOOL = "gemini-3.8-flash"
FIELDS = ("id", "image", "question", "options")
CHECKPOINT_FILES = ["scripts/native_answer_rl.py", "scripts/eval_native_tool_val.py",
                    "scripts/unified_closed_loop_train.py", "scripts/annotation/native_official.py",
                    "scripts/eval_native_sft_v1.py", "scripts/native_agent_trajectories.py"]
N = {"train": 2247, "dev": 556}
SMOKE_ATOL = 0.125


def load(p):
    return json.loads(Path(p).read_bytes())


def stream(p):
    with Path(p).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def by_id(rows):
    out = {}
    for row in rows:
        k = row["id"]
        if k in out or not k.isalnum():
            raise ValueError("Duplicate or unsafe sample identity")
        out[k] = row
    return out


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, allow_nan=False,
                                     sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def weights(check_contents):
    protocol = load(BASE / "protocol.json")
    base = Path(protocol["base"])
    download = base / ".spatialframe-download.json"
    meta = load(download)
    check(meta["status"] == "complete" and meta["resolved_revision"] == REV, "Unknown base revision")
    check(protocol["max_pixels"] == 262144 and protocol["token_ids"] == [[32], [33], [34], [35]], "Readout identity")
    check(protocol["adapter"]["weights_sha256"] == SFT, "SFT protocol mismatch")
    files = [(base / f["name"], f["sha256"]) for f in meta["files"] if f["name"] not in {".gitattributes", "README.md", "LICENSE"}]
    files.append((INIT / "adapter_model.safetensors", SFT))
    result = {}
    for path, expected in files:
        stat = path.stat()
        if check_contents:
            check(sha(path) == expected, "Weight/processor load failed verification: " + str(path))
        result[str(path.resolve())] = [expected, stat.st_size, stat.st_mtime_ns]
    return {"base_revision": REV, "adapter_sha256": SFT, "base_manifest_sha256": sha(download),
            "adapter_config_sha256": sha(INIT / "adapter_config.json"), "files": result}


def rotations(options):
    n = len(options)
    check(n in (2, 4) and all(o[:1] == "ABCD"[i] for i, o in enumerate(options)), "Invalid native option order")
    for shift in range(n):
        order = [(j + shift) % n for j in range(n)]
        out = rotated(options, shift)
        check(out == ["ABCD"[j] + options[k][1:] for j, k in enumerate(order)], "Rotation mapping")
        yield shift, order, out


def logits(v, n):
    check(isinstance(v, list) and len(v) == n and all(type(x) in (float,int) and math.isfinite(x) for x in v), "Invalid logits")
    return v


def path_bindings():
    deps = [Path(__file__).resolve(), *(Path(x) for x in CHECKPOINT_FILES),
            TR / "protocol.json", TR / "full_execution.json", TR / "queue.jsonl", TR / "full/inputs.jsonl",
            ARCHIVE / "audit.json", BASE / "sft.jsonl", BASE / "protocol.json",
            TRAIN / "train_inputs.jsonl", TRAIN / "sources.jsonl", DEV / "val_inputs.jsonl",
            DV / "protocol.json", DV / "packet.jsonl", Path("reports/native_tool_val_v1/protocol.json")]
    return {str(p.resolve()): sha(p) for p in deps}


def prepare(run):
    if (run / "protocol.json").is_file():
        verify_protocol(run)
        return
    from PIL import Image
    hist = load(ARCHIVE / "audit.json")
    old = load(TR / "protocol.json")
    val = load(DV / "protocol.json")
    direct = load(BASE / "protocol.json")
    published = load(TRAIN / "manifest.json")
    check(hist["frozen_protocol"] == old and old["init"] == val["init"] == SFT, "Unmatched answer checkpoint")
    check(old["model"] == val["model"] == TOOL and old["base_url"] == val["base_url"], "Unmatched observation model")
    check(old["queue"] == sha(TR / "queue.jsonl") and hist["input_bindings"]["inputs"] == sha(TR / "full/inputs.jsonl"), "Unbound training inputs")
    check(sha(TRAIN / "train_inputs.jsonl") == published["outputs"]["train_inputs.jsonl"] and
          sha(TRAIN / "sources.jsonl") == published["outputs"]["sources.jsonl"], "Train source release")
    check(val["dev"] == sha(DV / "packet.jsonl") and direct["evaluation"]["val_inputs.jsonl"] == sha(DEV / "val_inputs.jsonl"), "Unbound dev inputs")
    check(sha(BASE / "sft.jsonl") == load("reports/native_tool_val_v1/protocol.json")["direct_sha256"], "Unbound dev direct scores")
    check(sha("scripts/native_agent_trajectories.py") == load(TR / "full_execution.json")["runner"], "Changed student scorer")
    a = by_id(stream(TR / "full/inputs.jsonl"))
    val_direct = by_id(stream(BASE / "sft.jsonl"))
    inventories, partitions = {}, {}
    for split, pool, source_rows in [
            ("train", TR, stream(TRAIN / "sources.jsonl")),
            ("dev", DV, (r for r in stream(DEV / "sources.jsonl") if r["split"] == "val"))]:
        public = by_id(stream(TRAIN / "train_inputs.jsonl" if split == "train" else DEV / "val_inputs.jsonl"))
        queued = by_id(stream(TR / "queue.jsonl" if split == "train" else DV / "packet.jsonl"))
        sources = by_id(source_rows)
        check(len(public) == N[split] and public.keys() == queued.keys() == sources.keys(), "Incomplete source rows")
        check((a if split == "train" else val_direct).keys() == public.keys(), "Cached row set")
        rows = []
        for k, x in public.items():
            q, src = queued[k], sources[k]
            check(all(q[f] == x[f] for f in FIELDS) and src["image_sha256"] == q["image_sha256"], "Public row mismatch")
            obs_path = pool / "results" / (k + ".json")
            result = load(obs_path)
            check(result["id"] == k, "Tool result id")
            obs = result["observation"]
            available = obs["status"] == "ok"
            check(available or obs["status"] == "unavailable", "Unknown tool status")
            crop = None
            if available:
                with Image.open(x["image"]) as im:
                    crop = list(bounds(q, obs, pool, im.size))
                    check(0 <= crop[0] < crop[2] <= im.width and 0 <= crop[1] < crop[3] <= im.height, "Crop out of image")
            sample = {f:q[f] for f in FIELDS}
            sample.update(source_group=src["source_group"], category=q["category"], part=q["part"], route=q["route"],
                          image_sha256=q["image_sha256"], observation=obs["image"] if available else None,
                          marked_sha256=obs["proposed_image_sha256"] if available else None,
                          crop=crop, failure=obs.get("failure"), tool_record=str(obs_path.resolve()),
                          tool_record_sha256=sha(obs_path))
            list(rotations(x["options"]))
            n = len(x["options"])
            if split == "train":
                s = load(TR / "student" / (k + ".json"))
                check(all(a[k][f] == x[f] for f in FIELDS) and a[k]["observation"] == sample["observation"]
                      and s["crop"] == a[k]["crop"] == crop, "Historical train view mismatch")
                sample.update(direct0=logits(q["logits"], n), marked0=logits(s["logits"], n))
                check(available or sample["direct0"] == sample["marked0"], "Historical fallback mismatch")
            else:
                vd = val_direct[k]
                check(vd["shift"] == 0, "Invalid cached dev order")
                sample.update(direct0=logits(vd["logits"], n), marked0=None)
            rows.append(sample)
        inventories[split] = rows
        partitions[split] = {field:{row[field] for row in rows} for field in ("id", "source_group", "image_sha256")}
    for field in partitions["train"]:
        check(not partitions["dev"][field].intersection(partitions["train"][field]), "Train/dev overlap: "+field)
    bindings = path_bindings()
    model = weights(check_contents=True)
    for split, rows in inventories.items():
        atom(run / (split+"_input.json"), rows)
    atom(run / "protocol.json", dict(version=1, bindings=bindings, model=model,
         observation_model=TOOL, source_sha={split:sha(run/(split+"_input.json")) for split in N},
         rotation="new slot j contains original slot (j+shift)%n", seed=20260920,
         smoke_replay={"absolute_tolerance":SMOKE_ATOL,"same_argmax":True}))


def verify_protocol(run):
    p = load(run / "protocol.json")
    check(p["bindings"] == path_bindings() and weights(check_contents=False) == p["model"], "Frozen code, cache or model changed")
    for split in N:
        check(sha(run / (split+"_input.json")) == p["source_sha"][split], "Changed scoring manifest")
    return p


def check_saved(item, record, binding):
    check(record["available"] == bool(item["observation"]), "Changed availability")
    check(record["binding"] == binding and record["item_sha256"] == digest(item) and record["id"] == item["id"], "Incompatible saved result")
    check(record["available"] == bool(item["observation"]), "Changed scored availability")
    values = record["rotations"]
    check(len(values) == len(item["options"]), "Incomplete score record")
    for (shift, order, _), row in zip(rotations(item["options"]), values, strict=True):
        check(row["shift"] == shift and row["original_slot"] == order, "Invalid saved rotation")
        n = len(order)
        logits(row["direct"], n)
        logits(row["marked"], n)
        check(item["observation"] or row["direct"] == row["marked"], "Invalid fallback")
        if shift == 0:
            check(row["direct"] == item["direct0"], "Changed origin direct scores")
            if item["marked0"] is not None:
                check(row["marked"] == item["marked0"], "Changed origin marked scores")
    check(record["rotations_sha256"] == digest(values), "Changed stored logits")


def replay_delta(fresh, saved):
    logits(fresh, len(saved))
    difference=max(abs(a-b) for a,b in zip(fresh,saved,strict=True))
    check(difference<=SMOKE_ATOL and fresh.index(max(fresh))==saved.index(max(saved)),
          f"Historical cache replay failed: max absolute delta {difference}")
    return difference


def evaluate(run, stage):
    verify_protocol(run)
    binding = sha(run/"protocol.json")
    splits = N if stage in {"smoke","verify","all"} else [stage]
    model = proc = None
    import torch
    with torch.inference_mode():
        for split in splits:
            rows = load(run / (split+"_input.json"))
            prefix = run / ("smoke" if stage == "smoke" else "scores") / split
            if stage == "smoke":
                cases = {}
                for x in rows:
                    cases.setdefault((len(x["options"]), bool(x["observation"])), x)
                rows = list(cases.values())
            counters = Counter()
            replays = {}
            started = time.monotonic()
            for item in rows:
                k = item["id"]
                dest = prefix/(k+".json")
                if dest.exists():
                    saved=load(dest)
                    check_saved(item, saved, binding)
                    if stage=="smoke":
                        replays[k]=saved["replay_max_abs"]
                    counters["reused_items"] += 1
                    continue
                check(stage != "verify", "Missing scored item: " + k)
                check(sha(item["image"]) == item["image_sha256"] and sha(item["tool_record"]) == item["tool_record_sha256"], "Changed pixels or observation record")
                if item["observation"]:
                    check(sha(item["observation"]) == item["marked_sha256"], "Changed rendered pixels")
                if model is None:
                    model, proc = start_model(INIT,20260920,train=False)
                values = []
                physical = Counter()
                deltas = {}
                for shift, order, options in rotations(item["options"]):
                    row = dict(image=item["image"],question=item["question"],options=options)
                    marked = dict(row,image=item["observation"],crop=item["crop"]) if item["observation"] else None
                    raw = item["direct0"] if shift == 0 else forward(model, proc, row).tolist()
                    physical["original"] += shift != 0
                    if marked is None:
                        tool = raw
                    elif shift == 0 and item["marked0"] is not None:
                        tool = item["marked0"]
                    else:
                        tool = forward(model, proc, marked).tolist()
                        physical["marked"] += 1
                    if stage == "smoke" and shift == 0:
                        fresh = forward(model, proc, row).tolist()
                        deltas["direct"]=replay_delta(fresh,raw)
                        physical["smoke_replay_direct"]+=1
                        if marked is not None and item["marked0"] is not None:
                            deltas["marked"]=replay_delta(forward(model,proc,marked).tolist(),tool)
                            physical["smoke_replay_marked"]+=1
                    values.append(dict(shift=shift,original_slot=order,direct=raw,marked=tool))
                rec=dict(id=k,binding=binding,item_sha256=digest(item),rotations=values,rotations_sha256=digest(values),
                         available=bool(item["observation"]),real_forwards=dict(physical))
                if stage=="smoke":
                    replays[k]=rec["replay_max_abs"]=deltas
                check_saved(item,rec,binding)
                atom(dest,rec)
                counters["generated_items"] += 1
            if stage == "verify":
                check({p.stem for p in prefix.glob("*.json")} == {r["id"] for r in rows}, "Unexpected score file")
            if stage=="smoke":
                flat=[x for delta in replays.values() for x in delta.values()]
                summary=dict(binding=binding,split=split,probes=len(flat),max_absolute_delta=max(flat),
                             absolute_tolerance=SMOKE_ATOL,identical_argmax=True,individual_deltas=replays)
                atom(run/"smoke"/(split+"_replay.json"),summary)
            print(json.dumps(dict(stage=stage,split=split,total=len(rows),elapsed_seconds=round(time.monotonic()-started,2),**counters)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("stage",choices=["prepare","train","dev","all","smoke","verify"])
    args=parser.parse_args()
    run=args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    if args.stage=="prepare" and not (run/"protocol.json").exists():
        check(all(p.name in {"controller.lock","owner.json","train_input.json","dev_input.json"} for p in run.iterdir()),
              "Unexpected files in proposed new output directory")
    with exclusive(run):
        if args.stage=="prepare":
            prepare(run)
        else:
            evaluate(run,args.stage)


if __name__=="__main__":
    main()
