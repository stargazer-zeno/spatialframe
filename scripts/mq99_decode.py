"""Seal MQ99 paired decisions before scoring. Do not access QA labels.

python -B scripts/mq99_decode.py MQ91_RUN PREP_DIR GPU_DIR CAPTURE_SHA NEW_DIR
Reads pilot and full raw scores, and the previously sealed shared fallback.
"""
from pathlib import Path
import sys

import numpy as np

from mq8_data import digest, dump, read
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq91_backend import REVISION, SEED
from mq99_capture import READY, inputs, validate
from mq99_design import PLAN, PREV, specs, code, decode


def independent(r, jobs, raw):
    """Decode from rendered option B and the two physical marker positions."""
    values = {k:{} for k in ("X", "M")}
    for (key, swap, (_, text, _, _)), (a, b) in zip(jobs, raw, strict=True):
        table, options = text.split("\n")[1], text.split("\n")[-2:]
        a_word, b_word = [s[3:] for s in options]
        if key[0] == "X":
            require({a_word, b_word} == {"Red", "Blue"}, "paint labels")
            idx = ("Red", "Blue").index(b_word) ^ swap
            right = (idx == 1) == (r["h"] == 1)
            require(b_word+" marks the person's "+("right" if right else "left")+" "+r["part"]
                    in table, "mapping text")
        else:
            require({a_word, b_word} == {"Left", "Right"}, "side labels")
            right = b_word == "Right"
        values[key[0]][swap, int(not right)] = (b-a) if right else (a-b)
    return np.array([[[v[s, o] for o in range(2)] for s in range(2)] for v in values.values()])


def convert(rows, tasks, small, old, pilot, actual):
    require([d["task"]["j"] for d in pilot] == small and
            [d["task"]["j"] for d in actual] == list(tasks), "incomplete capture")
    prev = {j: validate(rec, rows[j], tasks[j], small.index(j)) for j, rec in zip(small, pilot)}
    records, drift = [], []
    stream = iter(actual)
    for j, (r, d) in enumerate(zip(rows, old, strict=True)):
        require(r["i"] == d["i"] and bool(r["xy"]) == (j in tasks), "eligibility")
        if not r["xy"]:
            fallback = d["pred"]["D"]
            require(fallback in (-1, 0, 1), "D")
            records.append(dict(i=r["i"], vote=[fallback]*2))
            continue
        z = validate(next(stream), r, tasks[j])
        if j in prev:
            drift.append(float(np.max(np.abs(z-prev[j]))))
        jobs = specs(r)
        out = decode(jobs, z)
        alt = independent(r, jobs, z)
        require(np.array_equal(alt, out["margin"]) and
                np.array_equal(sign(alt.mean((1, 2))), out["vote"]), "independent recode")
        records.append(dict(i=r["i"], **out))
    require(len(drift) == len(small) and max(drift) <= .25, "pilot drift")
    return records, max(drift)


def run(root, ready, gpu, pin, out):
    rows, tasks, small = inputs(root, ready)
    seal(root/"decode", PREV)
    old = load(root/"decode/decisions.json")
    full = seal(gpu/"capture", pin)
    pilot = seal(gpu/"pilot", full["pilot"])
    logs = {}
    for k, meta, ids in (("pilot", pilot, small), ("capture", full, list(tasks))):
        require(meta["mode"] == k and meta["plan"] == PLAN and meta["model"] == REVISION and
                meta["seed"] == SEED and meta["code"] == code(("mq99_wire", "mq99_capture",)) and
                meta["prepared"] == READY, "frozen revisions")
        logs[k] = read(gpu/k/"raw.jsonl")
        m = meta["metrics"]
        require((m["inputs"], m["tiles"], m["views"], m["tokens"], m["batches"]) ==
                (8*len(ids), 2*sum(tasks[j]["tiles"] for j in ids), 2*len(ids),
                 8*sum(tasks[j]["length"] for j in ids), sum(r["batches"] for r in logs[k])),
                "input budget")
    results, drift = convert(rows, tasks, small, old, logs["pilot"], logs["capture"])
    require(drift == full["metrics"]["pilot_max"], "pilot deviation")
    out.mkdir()
    checks = [v for r in logs["pilot"] for v in r["checks"]]
    count = sum(v["vote"][0] != v["vote"][1] for v in results)
    report = dict(capture=full["metrics"], pilot=pilot["metrics"], changed=count,
                  max_pp=round(count*100/len(results), 4),
                  native_comparisons=len(checks), sign_changes=sum(v["sign_changed"] for v in checks),
                  native_max={k:max(d[k] for d in checks) for k in ("single", "batch")},
                  fallback_inputs=348, fallback_tokens=load(ready/"summary.json")["fallback_tokens"])
    dump(out/"decisions.json", results)
    dump(out/"cost.json", report)
    dump(out/"seal.json", dict(plan=PLAN, capture=pin, ready=READY, mq91=PREV,
                               code=code(("mq99_wire", "mq99_capture", "mq99_decode")),
                               files={k:digest(out/k) for k in ("cost.json", "decisions.json")}))
    print(out.resolve(), digest(out/"seal.json"), report)


if __name__ == "__main__":
    root, ready, gpu, pin, out = sys.argv[1:]
    run(Path(root), Path(ready), Path(gpu), pin, Path(out))
