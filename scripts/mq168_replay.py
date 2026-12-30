"""Replay frozen MQ168 rules on the complete MQ146 CPU archive without labels.

python -B scripts/mq168_replay.py RUNS FIT PIN NEW_FOLDER
Validate the original receipt and preserve all tool calls and fallback decisions.
No trial can issue new observations.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, read
from mq72_agent import RULES
from mq72_observe import measurements
from mq77_inputs import load, seal
from mq77_policy import require
from mq79_axis import distance, stable
from mq79_prepare import parse
from mq122_policy import centers
from mq124_policy import observe
from mq139_native import requests
from mq141_requests import decode
from mq145_pairs import MODELS
from mq146_review import receipt as review
from mq147_receipt import snapshot, panels, limits
from mq150_data import run, array, same
from mq167_policy import geometric
from mq168_fit import trained, signature
from mq168_overlap import overlap
from mq168_policy import METHODS, predict, encode

PIN = "63082babafa3b6f4a52789291d038b9c7dae172a7d8663056bc940282cf64071"
METRICS = ("original", "circular")


def history(root):
    job, folder = run(root, "146_full_gpu"), run(root, "147_check")/"receipt"
    rows, stamp = snapshot("full", run(root, "146_job"), job)
    approved = load(folder/"receipt.json", PIN)
    require(approved["snapshot"] == stamp, "historical receipt")
    files, summary = panels(folder/"replay", rows, "full", stamp["stages"]["review"])
    require(approved["limits"] == limits(rows, files), "historical panels")
    return job, rows, files, summary


def measure(row, item, marker, pose, maps, lists):
    size, points = pose["cache"]["frame"]["value"]
    q, part = row["question"], row["part"]
    require(size == row["size"] and row["family"] == "human2" and part == item["part"]
            and q == item["question"] and item["options"] == row["options"], "frame identity")
    code, obs, _, _, votes = observe(q, points, size)
    x = np.r_[0, geometric(obs)]
    if item["kind"] == "geometry":
        field, s = RULES[code]
        require(votes[0] == item["vote"] and maps is None, "whole-frame geometry")
    else:
        require(code == "depth" and maps is not None and not votes[0], "depth eligibility")
        _, s, _ = parse(q)
        h = measurements(points, size, part)[0]
        xy = centers(points, size, part)
        require(marker["kind"] == "original" and marker["order"] == h and abs(s*h) == 1,
                "screen-to-body order")
        same(marker["xy"], xy)
        x[0] = int(stable(*distance(maps, xy)))*h
        field = "camera"
        code = "near" if s == 1 else "far"
    values = predict(x, field, s, item["kind"]+"_"+part, lists)
    require(values[0, 2] == item["vote"], "archived decision")
    return code, x, values


def reconstruct(job, rows, summary, lists):
    obs = read(job/"observed/data.jsonl")
    poses = read(job/"pose/data.jsonl")
    require(review(obs, poses, rows, job, False) == summary["tools"], "route or cost discrepancy")
    kind = np.array([r["items"]["Full"]["kind"] for r in obs])
    active = np.isin(kind, ("geometry", "depth"))
    parts = np.array([r["part"] or "none" for r in rows])
    expected = {("geometry","hand"):8, ("geometry","foot"):59, ("geometry","leg"):31,
                ("depth","foot"):35, ("depth","leg"):10}
    require(Counter(zip(kind[active], parts[active])) == expected, "measured rows")
    x = np.zeros((len(rows), 8), int)
    triples = np.zeros((len(rows), len(METHODS), 3), int)
    code = np.full(len(rows), "other", dtype="U24")
    for i in np.flatnonzero(active):
        item = obs[i]["items"]["Full"]
        marker = obs[i]["items"]["L"]
        maps = np.load(job/"observed"/f"{i}.npy", allow_pickle=False) if poses[i]["depth"] else None
        code[i], x[i], triples[i] = measure(rows[i], item, marker, poses[i], maps, lists)
    return dict(active=active, part=parts, kind=kind, code=code, x=x, triples=triples), obs


def model_replay(job, model, rows, obs, costs):
    logical = {k: Counter() for k in METRICS}
    approved = load(job/"review"/(model+".json"))["decisions"]
    raw = read(job/model/"raw.jsonl")
    for row, r, capture, expected in zip(rows, obs, raw, approved, strict=True):
        require(row["uid"] == capture["uid"] == r["uid"], "raw row")
        decoded = decode(r["items"], capture["jobs"], capture["packets"], model)
        require(decoded == expected, "saved decision or fee")
        full = r["items"]["Full"]
        for j, fee in enumerate(decoded["Full"]["fees"]):
            require(len(requests(full, j, model)) == fee.get("inputs", 0), "request count")
            logical["circular"].update(fee)
            if not j:
                logical["original"].update(fee)
    require(logical == costs["by_arm"]["Full"], "logical cost mismatch")
    return logical


def replay(root, fit, pin, out):
    lists = trained(fit, pin)
    job, rows, panels_old, summary = history(root)
    z, obs = reconstruct(job, rows, summary, lists)
    a = z["active"]
    risk, flags = overlap(root, fit, rows, a)
    out.mkdir()
    prices = {}
    for m in MODELS:
        prices[m] = model_replay(job, m, rows, obs, summary["models"][m])
        old = panels_old[m]["Full"]
        panel = {k: encode(rows, old, a, z["triples"][:, j, 2]) for j, k in enumerate(METHODS)}
        require(panel["Full"] == old, "Full letter identity")
        dump(out/(m+".json"), panel)
    require(trained(fit, pin) == lists, "training version")
    changes = {k: int(sum(z["triples"][:, j, 2] != z["triples"][:, 0, 2]))
               for j, k in enumerate(METHODS)}
    dump(out/"coverage.json", dict(measured=int(sum(a)), unchanged=int(sum(~a)), changes=changes,
         by_code=dict(Counter(z["code"][a].tolist())), overlap=risk, logical=prices,
         tools=summary["tools"]["logical"]["Full"],
         physical_history=dict(tools=summary["tools"]["physical"],
                               models={m:summary["models"][m]["physical"] for m in MODELS})))
    np.savez(out/"states.npz", **z, **{"seen_"+k:v for k,v in flags.items()})
    dump(out/"roster.json", rows)
    dump(out/"seal.json", dict(source=PIN, code=signature(), fit=pin,
                                files={p.name:digest(p) for p in out.iterdir()}))
    print("measured", sum(a), "differences", changes, "by code", dict(Counter(z["code"][a].tolist())))
    print("non-measured retained", sum(~a), "per model, all orders")
    print("sealed", digest(out/"seal.json"))


def frozen(fit, pin, out, replay_pin):
    trained(fit, pin)
    info = seal(out, replay_pin)
    require(info["code"] == signature() and info["source"] == PIN and info["fit"] == pin and
            set(info["files"]) == {"roster.json", "states.npz", "coverage.json",
                                   *(m+".json" for m in MODELS)}, "sealed replay")
    panels_now = {m: load(out/(m+".json")) for m in MODELS}
    return load(out/"roster.json"), array(out/"states.npz"), panels_now


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("runs", "fit", "pin", "out"):
        cli.add_argument(k, type=str if k == "pin" else Path)
    args = cli.parse_args()
    replay(args.runs, args.fit, args.pin, args.out)
