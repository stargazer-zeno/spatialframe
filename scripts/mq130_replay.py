"""Pack direct requests, then replay each MQ130 list in its own process.

python -B scripts/mq130_replay.py pack MQ129 RUN SELECTION_PIN
python -B scripts/mq130_replay.py run MQ129 RUN PACK_PIN R|X|C
Seal decisions and bills without labels. Use only the selected margins per arm.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq129_replay import BILL
import mq130_select as selection

M = "ba9b1a7064f0bb8a7b1fbb33db16470f12a79a477f0aaba643bb91c147f60f86"
ALL = "78e12b936ecf182dd14a3b59710316a779356dac5f454cb71b00ff7640437c46"
PACK = "86e6706671ffaef4e932847a0926fb999a8c50cf8849f3ca9165def34887c1d3"
METHODS = ("mean", "agree")
same = np.testing.assert_array_equal


def selected(root, pin):
    meta = seal(root/"selected", pin)
    require(meta["code"] == digest(Path(selection.__file__)) and meta["plan"] == digest(selection.PLAN)
            and meta["source"] == selection.SELECTED, "stale selection")
    return array(root/"selected/masks.npz")


def pack(prior, root, pin):
    d = selected(root, pin)
    source = seal(prior/"selected", selection.SELECTED)
    require(seal(prior/"All", PACK)["selected"] == source["files"]["All/seal.json"], "packet source")
    archive = load(prior/"All/paid.json")
    bank = {r["i"]: r for r in archive}
    require(len(bank) == len(archive) and set(bank) == set(d["ids"]), "archive membership")
    seal(prior/"blind/All", ALL)
    ledger = array(prior/"blind/All/votes.npz")
    same(d["ids"], ledger["ids"])
    for arm in selection.ARMS:
        out = root/"packets"/arm
        out.mkdir(parents=True)
        items = []
        for n in np.flatnonzero(d[arm]):
            r = bank[d["ids"][n]]
            require(r["kind"] == "direct" and d["C"][n], "not a single-side review")
            bill = ledger["bill"][n]
            same(bill[2:], [sum(r["tokens"]), 2*r["tiles"], r["tiles"]])
            items.append(dict(i=r["i"], pair=r["margins"], bill=bill.tolist()))
        dump(out/"requests.json", items)
        dump(out/"seal.json", dict(arm=arm, source=PACK, selected=pin, code=digest(Path(__file__)),
             files={"requests.json": digest(out/"requests.json")}))
        print(arm, len(items), digest(out/"seal.json"))


def decide(original, pair):
    """Right-positive on both orders. Failed agreement always keeps the tool vote."""
    x = np.asarray(pair, float)
    require(x.shape == (3, 2) and np.isfinite(x).all(), "bad direct request")
    require(abs(original) == 1, "one-sided tool vote")
    first, second = sign(x).T
    agree = (first != 0) & (first == second)
    return sign(x.mean(1)), np.where(agree, first, original), agree


def execute(d, baseline, arm, items):
    bank = {r["i"]: r for r in items}
    require(len(bank) == len(items) and set(bank) == set(d["ids"][d[arm]]), "unexpected packets")
    start = baseline["votes"]
    out = dict(ids=d["ids"], mean=start.copy(), agree=start.copy(), accepted=np.zeros_like(start, bool),
               bill=baseline["bill"].copy())
    for n in np.flatnonzero(d[arm]):
        r = bank[d["ids"][n]]
        require(d["C"][n] and len(set(start[n])) == 1 and not out["bill"][n].any(), "unpaid route")
        require(set(r) == {"i", "pair", "bill"} and len(r["bill"]) == len(BILL)
                and all(type(x) is int and x > 0 for x in r["bill"]), "sparse packet")
        out["mean"][n], out["agree"][n], out["accepted"][n] = decide(start[n, 0], r["pair"])
        out["bill"][n] = r["bill"]
    return out


def budget(bill):
    return dict(zip(BILL, bill.sum(0).tolist(), strict=True), inputs=2*int(sum(bill[:, 0] > 0)))


def run(prior, root, pin, arm):
    folder = root/"packets"/arm
    meta = seal(folder, pin)
    require(meta["code"] == digest(Path(__file__)) and meta["arm"] == arm
            and meta["source"] == PACK, "stale packet")
    d = selected(root, meta["selected"])
    seal(prior/"blind/M", M)
    base = array(prior/"blind/M/votes.npz")
    same(base["ids"], d["ids"])
    items = load(folder/"requests.json")
    result = execute(d, base, arm, items)
    for k, v in execute(d, base, arm, items[::-1]).items():
        same(v, result[k])
    costs = budget(result["bill"])
    require(costs["inputs"] == 624 + 2*len(items), "charge")
    out = root/"blind"/arm
    out.mkdir(parents=True)
    np.savez(out/"votes.npz", **result)
    dump(out/"budget.json", costs)
    dump(out/"seal.json", dict(arm=arm, selected=meta["selected"], packet=pin, base=M,
         code=digest(Path(__file__)), files={k: digest(out/k) for k in ("votes.npz", "budget.json")}))
    print(arm, costs, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("pack", "run"))
    cli.add_argument("prior", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("pin")
    cli.add_argument("arm", nargs="?", choices=selection.ARMS)
    args = cli.parse_args()
    if args.mode == "pack":
        pack(args.prior, args.root, args.pin)
    else:
        require(args.arm in selection.ARMS, "arm required")
        run(args.prior, args.root, args.pin, args.arm)
