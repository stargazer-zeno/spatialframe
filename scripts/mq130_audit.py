"""Independently verify both order scores, sparse decisions and charges before scoring.

python -B scripts/mq130_audit.py HAND43 LOWER43 MQ91 MQ121 MQ122 MQ129 RUN R_SHA X_SHA C_SHA
The private lock written here is the only accepted input to mq130_score.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, read
from mq49_cross import PINS
from mq61_score import array
from mq77_inputs import seal, load, MODELS
from mq77_policy import require
from mq116_inputs import PINS as IV
from mq122_score import REF
from mq123_frozen import TABLE
import mq130_replay as replay
from mq130_select import ARMS, PARTS, SELECTED

same = np.testing.assert_array_equal


def raw_qwen(hand, lower):
    q = {}
    for kind, folder in (("hand", hand), ("lower", lower)):
        meta = load(folder/"blind/seal.json", PINS[kind])
        for key in MODELS:
            seal(folder/key, meta["inputs"][key]["seal"])
            for r in read(folder/key/"logits.jsonl"):
                if r["view"] not in ("choice0", "choice1"):
                    continue
                j = int(r["view"][-1])
                loc = (kind, key, r["i"], j)
                require(loc not in q, "duplicate raw score")
                a, b = r["scores"][:2]
                q[loc] = b-a if j == 0 else a-b
    return q


def reconstruct(hand, lower, base, table, d):
    q = raw_qwen(hand, lower)
    cap = Path((base/"train.path").read_text().strip())/"data"
    seal(cap, IV["capture"])
    raw = read(cap/"raw.jsonl")
    by_id = {r["i"]: r for r in raw}
    require(len(raw) == len(by_id) and set(by_id) == set(d["ids"]), "IV alignment")
    token = {r["i"]: r for r in load(table/"tokenwork/table.json", TABLE)["rows"]}
    pairs = np.zeros((len(raw), 3, 2))
    fees = np.zeros((len(raw), 5), int)
    for n in np.flatnonzero(d["C"]):
        i = d["ids"][n]
        kind = "hand" if d["part"][n] == "hand" else "lower"
        for k, key in enumerate(MODELS):
            pairs[n, k] = [q[kind, key, i, j] for j in (0, 1)]
        r = by_id[i]
        j, l = [x for x, name in enumerate(r["keys"]) if name == "D"]
        require(j+1 == l and token[i]["sha"] == d["sha"][n], "direct inputs")
        a, b = r["logits"][j][:2]
        u, v = r["logits"][l][:2]
        pairs[n, 2] = [b-a, u-v]
        qcost = [sum(token[i]["costs"]["direct"][k]) for k in MODELS]
        fees[n] = [*qcost, r["tokens"][j]+r["tokens"][l], 2*r["tiles"], r["tiles"]]
    return pairs, fees


def check_lists(prior, d):
    seal(prior/"selected", SELECTED)
    s = array(prior/"selected/selection.npz")
    for k in ("ids", "part", "group"):
        same(s[k], d[k])
    c = s["kind"] == "single"
    same(c, d["C"])
    same(s["chosen"] & c, d["R"])
    for p in PARTS:
        part = s["part"] == p
        vals = sorted(-s["scores"][c & ~part])
        edge = vals[round(len(vals)/5)-1]
        same(-s["scores"][c & part] <= edge, d["X"][c & part])
    require(not (d["X"] & ~c).any(), "cross scope")


def main(hand, lower, base, history, table, prior, root, pins):
    folder = root/"blind"
    meta = {a: seal(folder/a, pin) for a, pin in zip(ARMS, pins, strict=True)}
    selected = meta["R"]["selected"]
    d = replay.selected(root, selected)
    check_lists(prior, d)
    for a, k in (("M", replay.M), ("All", replay.ALL)):
        seal(prior/"blind"/a, k)
    m, full = [array(prior/"blind"/a/"votes.npz") for a in ("M", "All")]
    seal(history/"blind", REF)
    ref = array(history/"blind/decisions.npz")
    for block in (m, full, ref):
        same(block["ids"], d["ids"])
    raw, fees = reconstruct(hand, lower, base, table, d)
    orig = m["votes"]
    same(orig[d["C"]], np.repeat(ref["side"][d["C"], None], 3, axis=1))
    same(fees[d["C"]], full["bill"][d["C"]])
    totals = raw.sum(2)
    direct = (totals > 2e-12).astype(int) - (totals < -2e-12).astype(int)
    for target in (full["votes"], ref["D_vote"]):
        same(direct[d["C"]], target[d["C"]])
    flip = np.all(raw*orig[:, :, None] < -1e-12, axis=2)
    agreed = (raw > 1e-12).all(2) | (raw < -1e-12).all(2)
    ledger = dict(M=replay.budget(m["bill"]))
    for a in ARMS:
        entry = meta[a]
        require(entry["arm"] == a and entry["selected"] == selected and entry["base"] == replay.M and
                entry["code"] == digest(Path(replay.__file__)), "replay binding")
        packet = root/"packets"/a
        header = seal(packet, entry["packet"])
        require(header["selected"] == selected and header["arm"] == a, "packet binding")
        items = load(packet/"requests.json")
        same([r["i"] for r in items], d["ids"][d[a]])
        same([r["pair"] for r in items], raw[d[a]])
        pred = array(folder/a/"votes.npz")
        same(pred["ids"], d["ids"])
        take = d[a][:, None]
        same(pred["mean"], np.where(take, direct, orig))
        same(pred["agree"], np.where(take & flip, -orig, orig))
        same(pred["accepted"], take & agreed)
        bill = m["bill"] + take*fees
        same(pred["bill"], bill)
        ledger[a] = load(folder/a/"budget.json")
        same([ledger[a][k] for k in replay.BILL], bill.sum(0))
        same(ledger[a]["inputs"], 624+2*int(d[a].sum()))
    dump(root/"budget.json", ledger)
    dump(root/"check.json", dict(n=len(orig), raw_order_scores=int(d["C"].sum()*6),
         reviewed_packets=sum(int(d[a].sum()) for a in ARMS), votes=len(ARMS)*orig.size*2,
         bills=len(ARMS)*len(orig), source="MQ43 hand/lower logits, MQ91 D, MQ121, MQ122 and MQ129"))
    dump(folder/"seal.json", dict(code=digest(Path(__file__)), selected=selected,
         files={a+"/seal.json": v for a, v in zip(ARMS, pins, strict=True)}))
    print(ledger, digest(folder/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=7, type=Path)
    cli.add_argument("pins", nargs=3)
    args = cli.parse_args()
    main(*args.paths, args.pins)
