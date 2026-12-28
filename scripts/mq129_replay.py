"""Replay one MQ129 policy from a sparse packet. No answers or reference votes.

python -B scripts/mq129_replay.py MQ122 MQ124 RUN SELECT_PIN ARM PAID_PIN NEW
Seal votes and per-question bills privately. Only aggregate budgets are public.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq122_inputs import coverage
import mq122_pack as pack
from mq122_replay import run
from mq123_frozen import TABLE
from mq124_replay import PAID_PIN
import mq129_select as selection

BILL = ("q4", "q8", "iv_tokens", "iv_tiles", "iv_encoded")
ARMS = ("M", "U", "All")
same = np.testing.assert_array_equal


def mask(d, arm):
    return {"M": np.zeros(len(d["ids"]), bool), "U": d["chosen"], "All": d["active"]}[arm]


def main(base, prior, root, pin, arm, paid_pin, out):
    folder = root/"selected"
    info = seal(folder, pin)
    require(info["plan"] == digest(selection.PLAN) and
            info["code"] == digest(Path(selection.__file__)), "selection version")
    d = array(folder/"selection.npz")
    orig, rows = selection.baseline(base, prior)
    same(orig["ids"], d["ids"])
    before = coverage(rows)
    used = mask(d, arm)
    if arm == "M":
        require(paid_pin == PAID_PIN, "baseline")
        paid, key = base/"paid", selection.SELECTED
    else:
        paid, key = root/arm, info["files"][arm+"/seal.json"]
        packet = load(folder/arm/"rows.json")
        for n, (r, v) in enumerate(zip(rows, packet, strict=True)):
            expected = selection.redirect(r, v["xy"]) if used[n] else r
            require(expected == v, "unrequested action")
        rows = packet
    meta = seal(paid, paid_pin)
    require(meta["selected"] == key and meta["code"] == digest(Path(pack.__file__)), "source")
    responses = load(paid/"paid.json")
    result = run(rows, responses)
    require(result == run(rows[::-1], responses) == run(rows, responses[::-1]), "ordering")
    same(list(result), d["ids"])
    fees = {r["i"]: r for r in load(base/"tokenwork/table.json", TABLE)["rows"]}
    costs, votes = [], []
    for row in rows:
        i, k = row["i"], row["kind"]
        v, iv = result[i]
        votes.append(v)
        entry = fees[i]
        require(entry["sha"] == row["sha"] and entry["part"] == row["part"], "token binding")
        q = [sum(entry["costs"][k][m]) if iv[0] else 0 for m in BILL[:2]]
        costs.append([*q, *iv])
    bill = np.asarray(costs)
    same((bill > 0).all(1), ~d["active"] | used)
    require(len(responses)*2 == before["inputs"] + int(2*used.sum()), "calls")
    ledger = dict(zip(BILL, bill.sum(0).tolist(), strict=True), review=int(used.sum()),
                  tools_before_review=before, inputs=len(responses)*2)
    out.mkdir()
    np.savez(out/"votes.npz", ids=d["ids"], votes=votes, bill=bill)
    dump(out/"budget.json", ledger)
    dump(out/"seal.json", dict(selected=pin, arm=arm, paid=paid_pin, code=digest(Path(__file__)),
         files={k: digest(out/k) for k in ("votes.npz", "budget.json")}))
    print(arm, ledger["inputs"], bill.sum(0), digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "prior", "root", "pin", "arm", "paid_pin", "out"):
        cli.add_argument(name, type=str if name in ("pin", "arm", "paid_pin") else Path)
    main(**vars(cli.parse_args()))
