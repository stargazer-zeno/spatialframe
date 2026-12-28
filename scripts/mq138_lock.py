"""Seal the three-model MQ138 predictions, actual request ledgers and model ties.

python -B scripts/mq138_lock.py MQ121 MQ122 MQ124 RUN SELECTED_SHA
Only budget.json is aggregate. Use neither references to correct sides nor labels.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import seal, load
from mq77_policy import require
from mq121_score import frozen as early
from mq122_score import REF
from mq122_replay import run
from mq123_frozen import TABLE
from mq124_score import frozen as baseline
from mq133_lock import cost_vector
from mq138_policy import ARMS, PAID
import mq138_select as sel

BASE = "0802f8aa0816aed72080e61c4c6bf030d45dcafec61bb6b95cadae5cdf0d1638"
LAZY = "dbf64ba21adffb3ea21e625cb80ec1ada465078c2bfa4ba0ba0d296f20984276"
FIELDS = ("inputs", "q4", "q8", "iv_tokens", "iv_tiles", "iv_encoded", "frame_poses",
          "depth_views", "detection_images", "detection_categories", "crop_poses")
same = np.testing.assert_array_equal


def selected(root, pin):
    path = root/"selected"
    meta = seal(path, pin)
    require(meta["code"] == digest(Path(sel.__file__)) and meta["plan"] == digest(sel.PLAN)
            and meta["policy"] == digest(Path(sel.policy.__file__)) and meta["people"] == sel.PEOPLE,
            "schedule version")
    rows = load(path/"routes.json")
    d = array(path/"roster.npz")
    require(set(rows) == set(ARMS) and all(len(x) == len(d["ids"]) == 609 for x in rows.values()),
            "schedule membership")
    return d, rows


def archive(prior, base, measures, d):
    ref = early(prior, REF)
    obs, old, _ = baseline(base, measures, BASE)
    seal(base/"blind", LAZY)
    lazy = array(base/"blind/decisions.npz")
    meta = load(measures/"blind/seal.json", BASE)
    seal(base/"paid", meta["source"])
    packets = run(load(base/"selected/rows.json"), load(base/"paid/paid.json"))
    same(list(packets), lazy["ids"])
    same([v for v, _ in packets.values()], lazy["values"])
    same([c for _, c in packets.values()], lazy["costs"])
    ix = np.argsort(ref["ids"])
    for k in ("ids", "sha", "part", "group"):
        same(ref[k][ix], d[k])
        same(ref[k], obs[k])
    same(lazy["ids"], ref["ids"])
    same(ref["KV_vote"], lazy["values"])
    same(ref["L_vote"][:, :2], ref["A_vote"][:, :2])
    gap = ref["h"] == 0
    for k in ("L", "A"):
        same(ref[k+"_vote"][gap], ref["D_vote"][gap])
        same(ref[k+"_cost"][gap], ref["D_cost"][gap])
    fees = {r["i"]: r for r in load(base/"tokenwork/table.json", TABLE)["rows"]}
    require(len(fees) == 609 and set(fees) == set(d["ids"]), "fee sources")
    return {k: v[ix] for k, v in ref.items()}, old["M"][ix], fees


def model_call(arm, kind, i, ref):
    """Select exactly the stored double-order prompt. Never repair a tie."""
    require(kind in PAID, "unexpected model call")
    anonymous = arm in ("L", "Anonymous")
    if kind == "direct":
        code = "D"
    elif kind == "original":
        require(ref["h"][i] != 0, "no original pair")
        code = "L" if anonymous else "A"
    else:
        require(ref["V"][i] == 3 and ref["part"][i] != "hand", "unavailable restoration")
        code = "AV"
    votes = ref[code+"_vote"][i].copy()
    tokens = ref[code+"_cost"][i]
    if kind == "restored" and anonymous:
        votes[2] = ref["VL_vote"][i]
        tokens = ref["VL_cost"][i]
    tiles = int(ref["tiles"][i])
    require(tiles > 0 and tokens > 0 and np.isin(votes, [-1, 0, 1]).all(), "archived response")
    return votes, [int(tokens), 2*tiles, tiles if kind == "direct" else 2*tiles]


def execute(arm, rows, d, ref, fees):
    votes = np.zeros((len(rows), 3), int)
    costs = np.zeros((len(rows), len(FIELDS)), int)
    for i, r in enumerate(rows):
        k, use = r["kind"], r["use"]
        costs[i, 6:] = [use["frame"], use["depth"], bool(use["detector"]), use["detector"], len(use["boxes"])]
        if k in PAID:
            require(not r["vote"], "model plus vote")
            if k != "direct":
                order = ref["h" if k == "original" else "alt"][i]
                require(r["order"] == order and len(r["xy"]) == 2, "screen mapping")
            idx = int(d["ids"][i])
            row = dict(i=idx, part=d["part"][i], sha=d["sha"][i])
            votes[i], iv = model_call(arm, k, i, ref)
            costs[i, :6] = cost_vector(row, fees[idx], k)+iv
        else:
            require(k in ("geometry", "depth", "single", *sel.policy.NEW)
                    and r["vote"] in (-1, 1) and not r["xy"], "incomplete tool action")
            votes[i] = r["vote"]
    return votes, costs


def ledger(costs, ix):
    return {k: dict(zip(FIELDS, x[ix].sum(0).tolist(), strict=True)) for k, x in costs.items()}


def main(prior, base, measures, root, pin):
    d, rows = selected(root, pin)
    ref, original, fees = archive(prior, base, measures, d)
    votes, costs = {}, {}
    for arm in ARMS:
        votes[arm], costs[arm] = execute(arm, rows[arm], d, ref, fees)
    same(votes["M"], original)
    for key, branch in zip(("D", "L", "X"), ("D", "L", "A"), strict=True):
        same(votes[key], ref[branch+"_vote"])
    same(votes["Full"][:, :2], votes["Anonymous"][:, :2])
    info = load(root/"selected/coverage.json")
    book = {k: ledger(costs, m) for k, m in sel.subset(d).items()}
    for k, group in book.items():
        for arm, fees in group.items():
            for field in ("inputs", *FIELDS[6:]):
                require(fees[field] == info[k][arm][field], "usage")
    out = root/"blind"
    out.mkdir()
    np.savez(out/"votes.npz", ids=d["ids"], **votes)
    np.savez(out/"costs.npz", **costs)
    dump(out/"budget.json", book)
    dump(out/"seal.json", dict(selected=pin, code=digest(Path(__file__)), source=BASE, original=REF,
         table=TABLE, files={k: digest(out/k) for k in ("votes.npz", "costs.npz", "budget.json")}))
    for k, v in book["all"].items():
        print(k, v)
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=4, type=Path)
    cli.add_argument("pin")
    args = cli.parse_args()
    main(*args.paths, args.pin)
