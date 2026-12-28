"""Run MQ122 in a fresh process from routes and a sparse response packet.

python -B scripts/mq122_replay.py SELECTED PAID PAID_PIN NEW
No reference predictions or labels. Only budget.json is public.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_policy import require
from mq77_inputs import seal, load
import mq122_policy as policy


def one(r, packet):
    """Consume at most one packet. Reject extra, unrequested or missing fields."""
    calls = []
    def request(kind):
        require(not calls and packet is not None, "missing or duplicate response")
        require(set(packet) == {"i", "kind", "tiles", "tokens", "margins"}
                and packet["kind"] == kind and packet["i"] == r["i"], "wrong arm or row")
        t, cost = packet["tiles"], packet["tokens"]
        require(type(t) is int and t > 0 and len(cost) == 2
                and all(type(c) is int and c > 256*t for c in cost), "IV budget")
        calls.append((sum(cost), 2*t, t if kind == "direct" else 2*t))
        return packet["margins"]
    answer = policy.predict(r["kind"], r["vote"], r["order"], request)
    require(bool(calls) == (packet is not None), "unused response")
    return answer.tolist(), calls[0] if calls else (0, 0, 0)


def run(rows, paid):
    ids = {r["i"] for r in rows}
    bank = {x["i"]: x for x in paid}
    require(len(ids) == len(rows) and len(bank) == len(paid)
            and set(bank) == {r["i"] for r in rows if r["kind"] in policy.PAID}, "packet membership")
    return {r["i"]: one(r, bank.get(r["i"])) for r in rows}


def budget(costs, take):
    use = costs[take]
    return dict(n=int(take.sum()), inputs=2*int(sum(use[:, 0] > 0)),
                iv_tokens=int(use[:, 0].sum()), iv_tiles=int(use[:, 1].sum()),
                iv_encoded=int(use[:, 2].sum()))


def main(selected, paid, pin, out):
    meta = seal(paid, pin)
    info = seal(selected, meta["selected"])
    require(info["policy"] == digest(Path(policy.__file__)), "changed policy")
    rows = load(selected/"rows.json")
    packet = load(paid/"paid.json")
    result = run(rows, packet)
    require(result == run(rows[::-1], packet) == run(rows, packet[::-1]), "ordering effect")
    ids = np.array(list(result))
    kind = np.array([r["kind"] for r in rows])
    values = np.array([v for v, _ in result.values()])
    costs = np.array([c for _, c in result.values()])
    ledger = {k: budget(costs, kind == k) for k in policy.PAID+policy.FREE}
    ledger["all"] = budget(costs, np.ones(len(kind), bool))
    require(ledger["all"]["inputs"] == load(selected/"coverage.json")["all"]["inputs"], "inputs")
    out.mkdir()
    np.savez_compressed(out/"decisions.npz", ids=ids, kind=kind, values=values, costs=costs)
    dump(out/"budget.json", ledger)
    dump(out/"seal.json", dict(paid=pin, code=digest(Path(__file__)),
         files={k: digest(out/k) for k in ("decisions.npz", "budget.json")}))
    print(ledger, digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selected", type=Path)
    p.add_argument("paid", type=Path)
    p.add_argument("pin")
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))
