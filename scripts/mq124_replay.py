"""Execute MQ124 arms with sparse paid responses. No labels or KV reference votes.

python -B scripts/mq124_replay.py MQ122 SELECTED SELECTED_PIN NEW
Freeze model outputs and request costs before computing changes from KV.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq122_inputs import coverage
from mq122_policy import PAID
from mq122_replay import run, budget
from mq123_inputs import SELECTED
from mq123_frozen import TABLE
import mq124_inputs as inputs

PAID_PIN = "102ed32c7d4dd16d359a73233fa095c5c936ec9e4809b6ce0b52de4dab659290"
same = np.testing.assert_array_equal


def schedule(row, vote):
    if row["h"] or not vote:
        return dict(row)
    require(vote in (-1, 1) and row["kind"] in ("direct", "restored", "single"), "arm")
    return dict(row, kind="geometry", vote=int(vote), xy=[], order=1,
                use=dict(depth=0, detector=0, crop=0))


def execute(rows, responses, fees):
    """Only the selected packets are passed to the per-question executor."""
    requested = {r["i"] for r in rows if r["kind"] in PAID}
    paid = [r for r in responses if r["i"] in requested]
    result = run(rows, paid)
    require(result == run(rows[::-1], paid[::-1]), "order effect")
    cost = np.asarray([c for _, c in result.values()])
    iv = budget(cost, np.ones(len(rows), bool))
    qwen = [0, 0]
    for r in rows:
        if r["i"] not in requested:
            continue
        entry = fees[r["i"]]
        require(entry["sha"] == r["sha"], "token binding")
        for j, k in enumerate(("q4", "q8")):
            qwen[j] += sum(entry["costs"][r["kind"]][k])
    use = coverage(rows)
    require(use["inputs"] == iv["inputs"], "input count")
    return np.asarray([v for v, _ in result.values()]), cost, dict(**use, iv_tokens=iv["iv_tokens"],
          iv_encoded=iv["iv_encoded"], iv_tiles=iv["iv_tiles"], q4=qwen[0], q8=qwen[1])


def main(base, folder, pin, out):
    info = seal(folder, pin)
    require(info["plan"] == digest(inputs.PLAN) and info["policy"] == digest(Path(inputs.policy.__file__))
            and info["code"] == digest(Path(inputs.__file__)), "selection version")
    data = array(folder/"measures.npz")
    seal(base/"selected", SELECTED)
    rows = load(base/"selected/rows.json")
    for k in ("i", "sha", "part", "code", "h"):
        same([r[k] for r in rows], data["ids" if k == "i" else k])
    gap = data["h"] == 0
    active = gap & (data["M"] != 0)
    require(active.any(), "no support, stop at coverage")
    require(seal(base/"paid", PAID_PIN)["selected"] == SELECTED, "source")
    responses = load(base/"paid/paid.json")
    fees = {r["i"]: r for r in load(base/"tokenwork/table.json", TABLE)["rows"]}
    results, ledger = dict(ids=data["ids"]), {}
    for k in inputs.ARMS:
        route = [schedule(r, vote) for r, vote in zip(rows, data[k], strict=True)]
        pred, cost, use = execute(route, responses, fees)
        results[k], results[k+"_cost"] = pred, cost
        applied = gap & (data[k] != 0)
        require(not (applied & ~active).any(), "control scope")
        ledger[k] = dict(use, extra_geometry=int(applied.sum()),
                         replaced=dict(Counter(r["kind"] for r, v in zip(rows, applied, strict=True) if v)))
    out.mkdir()
    np.savez(out/"votes.npz", **results)
    dump(out/"budget.json", ledger)
    dump(out/"seal.json", dict(selected=pin, code=digest(Path(__file__)), source=PAID_PIN,
         files={k: digest(out/k) for k in ("votes.npz", "budget.json")}))
    print(ledger["M"], digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "folder", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(cli.parse_args()))
