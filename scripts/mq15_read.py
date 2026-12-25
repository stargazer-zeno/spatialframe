"""Verify both sealed MQ15 runs before opening answers, then write aggregate JSON.

From the project root run python -B scripts/mq15_read.py TASK STAGE NEW.json.
STAGE ends in {dev,hold}/{around,video} and holds plan/ and gpu/<model>/.
No frame, model, original dataset or accelerator access is needed.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from mq8_data import digest, dump
from mq10_crops import REVISIONS
from mq14_data import require
import mq15_around as around
from mq15_infer import CLASSES, LIMITS, N, budget_ok
from mq15_inputs import ARMS, order
from mq15_stats import SEED, summarize
import mq15_video as video

RUN_FILES = ("config.json", "logits.jsonl", "throughput.json", "cost.json")
PLAN_FILES = ("public.jsonl", "public.seal.json", "labels.jsonl", "split.json")
TRAIN = {"around": around.TRAIN, "video": video.TRAIN}
BATCH = 4
# Development ran before separating projected sleep and active time.
DEV_INFER = "c4ad17e47a94f84ea9d3d1f9dc9a5e0117fce889075949f35d69e82cf4badc88"


def code(name):
    return digest(Path(__file__).with_name("mq15_" + name + ".py"))


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def integer(value):
    return type(value) is int and value >= 0


def signature(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def load(path, expected=None, lines=False):
    # Parse exactly the bytes that were verified, including the JSONL files.
    data = path.read_bytes()
    actual = sha256(data).hexdigest()
    require(expected is None or actual == expected, "Digest mismatch for " + path.name)
    if lines:
        return [json.loads(row, object_pairs_hook=unique) for row in data.splitlines()]
    return json.loads(data, object_pairs_hook=unique), actual


def files_of(seal, names):
    files = seal["files"]
    require(set(files) == set(names) and all(map(signature, files.values())), "Invalid file manifest")
    return files


def safe_fields(obj, keys):
    result = {k: obj[k] for k in keys}
    require(all(isinstance(v,str) and re.fullmatch(r"[a-zA-Z0-9.+()_ -]{1,160}", v)
                for v in result.values()), "Unexpected software version or device")
    return result


def costs(root, files, seal, modes, n, throttle):
    arms, _ = load(root/"cost.json", files["cost.json"])
    batch, _ = load(root/"throughput.json", files["throughput.json"])
    require(set(arms) == set(modes), "Missing or extra cost arm")
    for mode, row in arms.items():
        require(set(row) == {"n","input_tokens","visual_tokens","seconds"}
                and integer(row["n"]) and row["n"] == n
                and number(row["seconds"]) and row["seconds"] > 0
                and integer(row["input_tokens"]) and integer(row["visual_tokens"])
                and row["input_tokens"] >= row["visual_tokens"] + n
                and (row["visual_tokens"] == 0) == (mode in ("text","options","text_no_box","template")),
                "Invalid per-arm cost")
    for k in ("n", "input_tokens", "visual_tokens"):
        require(integer(seal[k]) and seal[k] == sum(r[k] for r in arms.values()), "Wrong total " + k)
    elapsed, rest = seal["elapsed"], seal.get("rest", 0)
    require(integer(seal["peak"]) and seal["peak"] > 0 and number(elapsed)
            and number(rest) and budget_ok(elapsed,rest) and (throttle > 0) == (rest > 0)
            and rest + sum(r["seconds"] for r in arms.values()) <= elapsed + 1e-6,
            "Invalid wall time, rest or peak memory")
    fields = {"contexts","seconds","estimated_total_s","visual_tokens"}
    pause = batch.get("estimated_rest_s",0)
    require(set(batch) in (fields,fields|{"estimated_rest_s"})
            and integer(batch["contexts"]) and batch["contexts"] == BATCH*len(modes)
            and number(batch["seconds"]) and 0 < batch["seconds"] <= elapsed
            and number(batch["estimated_total_s"]) and batch["seconds"] <= batch["estimated_total_s"]
            and number(pause) and budget_ok(batch["estimated_total_s"],pause)
            and (pause == 0 or (throttle > 0 and pause*batch["contexts"]/seal["n"] <= min(rest,batch["seconds"])))
            and integer(batch["visual_tokens"]) and 0 < batch["visual_tokens"] <= seal["visual_tokens"],
            "Invalid first batch")
    return dict(n=seal["n"], input_tokens=seal["input_tokens"], visual_tokens=seal["visual_tokens"],
                peak=seal["peak"], elapsed=elapsed, rest=rest, first_batch=batch, arms=arms)


def load_model(root, model, meta, jobs):
    task, n = meta["task"], meta["n"]
    modes = ARMS[task]
    seal, h = load(root/"seal.json")
    files = files_of(seal, RUN_FILES)
    cfg, _ = load(root/"config.json", files["config.json"])
    expected = dict(batch=BATCH, task=task, split=meta["split"], seed=SEED, model=model,
                    revision=REVISIONS[model], code=code("infer"), renderer=code("inputs"),
                    jobs=jobs, pixels=list(LIMITS[task]), arms=list(modes), labels=CLASSES, dtype="bfloat16")
    if meta["split"] == "dev" and cfg["code"] == DEV_INFER:
        expected["code"] = DEV_INFER
    require(all(cfg[k] == v for k,v in expected.items()), "Model, code, plan or inference config mismatch")
    tokens = cfg["tokens"]
    require(len(tokens) == 4 and all(isinstance(t,list) and len(t)==1 and integer(t[0]) for t in tokens)
            and len({t[0] for t in tokens}) == 4, "Invalid letter tokens")
    env = safe_fields(cfg, ("torch","transformers","pillow","device","dtype"))
    env.update(safe_fields(dict(python=cfg["python"].split()[0]), ("python",)))
    throttle, fraction = cfg.get("throttle",0), cfg.get("memory_fraction",1)
    require(number(throttle) and 0 <= throttle <= 10 and number(fraction) and 0 < fraction <= 1,
            "Invalid resource configuration")
    env.update(throttle=throttle, memory_fraction=fraction, batch=BATCH, pixels=cfg["pixels"])
    cost = costs(root, files, seal, modes, n, throttle)
    rows = load(root/"logits.jsonl", files["logits.jsonl"], lines=True)
    require(len(rows) == cost["n"], "Incomplete prediction file")
    scores = {mode:np.empty((n,4)) for mode in modes}
    for pos, row in enumerate(rows):
        block, offset = divmod(pos, len(modes)*BATCH)
        mode, i = modes[offset//BATCH], block*BATCH + offset%BATCH
        require(set(row) == {"index","mode","scores"} and integer(row["index"])
                and row["index"] == i and row["mode"] == mode, "Unexpected prediction order")
        values = row["scores"]
        require(isinstance(values,list) and len(values)==4 and all(map(number,values)),
                "Expected four finite logits")
        # The rendered letter j denotes the original option order(mode)[j].
        # Role exchange already inverts the option contents in place.
        scores[mode][i,order(mode)] = values
    return dict(revision=cfg["revision"], inference_code=cfg["code"], env=env, tokens=tokens, hashes={**files,"seal.json":h},
                cost=cost, strata={}), scores


def check_around(split, manifest, labels, public):
    folders = manifest["ordered_folders"]
    selected = folders[:around.CUT] if split=="dev" else folders[around.CUT:]
    donors = manifest["donor_folders"]
    require(manifest["train"] == TRAIN["around"] and manifest["seed"] == SEED
            and manifest["cut"] == around.CUT and manifest["repeated_across_folders"] == 0
            and len(folders)==27 and folders==sorted(set(folders))
            and selected == manifest["selected"] and len(labels)==8*len(selected)
            and sorted(donors)==list(range(len(selected))), "Invalid Around split")
    frames = {f["path"]:f for f in manifest["frames"]}
    base = 0 if split=="dev" else 4*around.CUT
    for i,(label,row) in enumerate(zip(labels,public)):
        src, j = label["source"], i//8
        require(around.fingerprint(src) == selected[j] and donors[j] != j
                and row["donor"] == 8*donors[j] + i%8//4*4
                and label["pair"] == base+i//2 and label["turn"] == around.TURNS[i%2]
                and row["query"] == 1+i//2%2, "Around pair, turn or donor mismatch")
        match = around.QUESTION.fullmatch(row["question"])
        require(match and match.groups()[:3] == (around.VIEWS[i//4%2], str(row["query"]+1), label["turn"]),
                "Around question out of order")
        require(len(row["frames"])==3 and row["frames"] == public[i//4*4]["frames"]
                and all(frames[f["path"]]["sha"] == f["sha"] and frames[f["path"]]["folder"] == src
                        for f in row["frames"]), "Around frame mismatch")
    return {}


def check_video(plan, split, manifest, labels, public):
    identity = manifest["identity"]
    require(identity["seed"] == SEED and identity["train"] == video.TRAIN
            and identity["code"] == code("video") and signature(identity["index"]), "Bad video identity")
    if split == "hold":
        dev = plan.parents[2]/"dev"/"video"/"plan"
        seal, _ = load(dev/"labels.seal.json", manifest["dev_seal"])
        prior, _ = load(dev/"split.json", seal["files"]["split.json"])
        require(signature(manifest["dev_seal"]) and prior["split"] == seal["split"] == "dev"
                and prior["identity"] == identity and prior["pools"] == manifest["pools"],
                "Hold video pool differs from frozen plan")
    else:
        require(manifest["dev_seal"] is None, "Unexpected prior seal")
    pools = manifest["pools"]
    rows = [r for t in video.TYPES for s in ("dev","hold") for r in pools[t][s]]
    require(len(set(r["source"] for r in rows)) == len(rows) and len(manifest["media"]) == len(labels),
            "Repeated video source or incomplete media audit")
    size = video.SIZE[split]
    for j,typ in enumerate(video.TYPES):
        pool = {r["id"]:r for r in pools[typ][split]}
        for i in range(j*size,(j+1)*size):
            label, row, media = labels[i], public[i], manifest["media"][i]
            idx = label["id"]
            require(integer(idx) and idx in pool and media["id"] == idx and signature(media["media_sha256"])
                    and number(media["decode_save_s"]) and media["decode_save_s"]>=0
                    and label["type"] == typ and row["donor"] == j*size+(i+size//2)%size,
                    "Video stratum, media or donor mismatch")
            item = pool[idx]
            _, indices = video.sampled_times(item["start"],item["end"],item["ref"])
            frames = row["frames"]
            require(label["source"] == item["source"] and item["type"] == typ
                    and item["fingerprint"] == video.token(item["videoID"],row["question"],row["options"])
                    and row["indices"] == indices and len(frames)==32
                    and all(number(f["time"]) and signature(f["sha"]) for f in frames)
                    and all(a["time"] < b["time"] for a,b in zip(frames,frames[1:])),
                    "Video input and source pool mismatch")
    return dict(index=identity["index"], decoders=safe_fields(identity["decoders"],("av","pillow","pyarrow")),
                dev_seal=manifest["dev_seal"])


def load_labels(plan, meta, public, inputs):
    seal, h = load(plan/"labels.seal.json")
    files = files_of(seal, PLAN_FILES)
    require(seal == dict(meta,files=files) and all(files[k]==v for k,v in inputs.items()),
            "Scoring and public plans disagree")
    manifest, _ = load(plan/"split.json", files["split.json"])
    require(manifest["split"] == meta["split"], "Wrong split")
    labels = load(plan/"labels.jsonl", files["labels.jsonl"], lines=True)
    ids = [r["id"] for r in labels]
    require(len(labels) == len(set(ids)) == meta["n"]
            and ids == manifest["selected_ids" if "selected_ids" in manifest else "selected"]
            and all(integer(r["gold"]) and r["gold"] < 4 and isinstance(r["source"],str)
                    and r["source"] for r in labels), "Bad label values, count or order")
    return labels, manifest, {**files, "labels.seal.json":h}


def score(task, stage):
    split, plan = stage.parent.name, stage/"plan"
    require(stage.name == task and split in N[task], "Expected {dev,hold}/TASK")
    n = N[task][split]
    meta = dict(split=split, n=n, train=TRAIN[task], seed=SEED, code=code(task))
    seal, h = load(plan/"public.seal.json")
    files = files_of(seal, ("public.jsonl",))
    require(seal == dict(meta,files=files), "Public plan version mismatch")
    jobs = files["public.jsonl"]
    public = load(plan/"public.jsonl", jobs, lines=True)
    keys = {"question","options","frames","donor","query" if task=="around" else "indices"}
    require(len(public)==n and all(set(r)==keys and integer(r["donor"]) and r["donor"]<n
            and isinstance(r["options"],list) and len(set(r["options"]))==len(r["options"])==4
            for r in public), "Bad public rows")
    models, scores = {}, {}
    for name in REVISIONS:
        models[name], scores[name] = load_model(stage/"gpu"/name, name, dict(meta,task=task), jobs)

    builds = {item["inference_code"] for item in models.values()}
    require(len(builds)==1, "Different inference builds for one task")
    # Neither the answer manifest nor the answers are read above this line.
    labels, manifest, inputs = load_labels(plan, meta, public, {**files,"public.seal.json":h})
    if task=="around":
        extra = check_around(split, manifest, labels, public)
        strata = ("around",)
    else:
        extra = check_video(plan, split, manifest, labels, public)
        strata = video.TYPES
    gate = {}
    for typ in strata:
        ix = [i for i,r in enumerate(labels) if r.get("type","around")==typ]
        local = {index:j for j,index in enumerate(ix)}
        rows = [dict(public[i], donor=local[public[i]["donor"]]) for i in ix]
        targets = [labels[i] for i in ix]
        gates = []
        for name, model in models.items():
            subset = {mode:arr[ix] for mode,arr in scores[name].items()}
            summary = summarize(task, subset, targets, rows, split)
            model["strata"][typ] = summary
            gates.append(summary["gate"])
        gate[typ] = dict(visual=all(g["visual"] for g in gates),
                         method=all(g["method"] for g in gates) if task=="video" else None)
    hashes = {k:code(k) for k in (task,"inputs","infer","stats","read")}
    hashes["infer"] = builds.pop()
    return dict(task=task, split=split, n=n, seed=SEED, train=TRAIN[task], inputs=inputs,
                hashes=hashes, scoring_env=dict(python=sys.version.split()[0], numpy=np.__version__),
                models=models, gate=gate, **extra)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=ARMS)
    parser.add_argument("stage",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    result = score(args.task, args.stage)
    dump(args.out, result)
    print(args.task, result["split"], result["n"], result["gate"])
