"""Freeze MQ137 votes and per-image bills before opening training answers.

python -B scripts/mq137_lock.py MQ132 MQ134 MQ136 RUN SELECTED_SHA
Use only the original E branch and the paid subset of person observations.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq136_lock import summarize
from mq136_score import sealed
import mq137_select as sel

LAST = "37dbc78e01148b223bd2ff926fec6d5f8da55847296e855b757d7a77909df671"
ARMS = ("E", *sel.ARMS)
same = np.testing.assert_array_equal


def inputs(prior, base, last, root, pin):
    info = seal(root/"selected", pin)
    require(info["code"] == digest(Path(sel.__file__)) and info["plan"] == digest(sel.PROTOCOL)
            and info["previous"] == sel.BEFORE and info["raw"] == sel.SOURCES["lower"], "observations")
    d, z, v = sealed(prior, base, last, LAST)
    fees = array(last/"blind/costs.npz")["E"]
    t = array(root/"selected/observations.npz")
    same(t["ids"], d["ids"])
    same(t["live"], sel.eligible(z["direction"], z["box"], z["pol"], z["people"]))
    return d, z, t, v["E"], fees


def replay(d, z, t, base, prior):
    """Preserve E's detector, frame and depth work. A veto keeps E's model calls too."""
    votes, bills = {"E": base}, {"E": prior}
    m = t["live"]
    same(prior[m, 5], np.ones(int(m.sum()), int))
    same(prior[m, 6], d["categories"][m])
    require(not prior[m, 7].any(), "original branch already paid for a person pose")
    for arm in sel.ARMS:
        v, b = base.copy(), prior.copy()
        for i in np.flatnonzero(m):
            charged = t["ask_"+arm][i]
            def request(k):
                require(charged[k-1], "unpaid person")
                return t["side"][i, k-1]
            vote, asks = sel.resolve(arm, z["people"][i], t["area"][i], request)
            same(np.flatnonzero(charged)+1, asks)
            require(t[arm][i] == vote, "vote changed")
            b[i, 7] += len(asks)
            if vote:
                v[i] = vote
                b[i, :3] = 0
        require(not t[arm][~m].any() and not t["ask_"+arm][~m].any()
                and np.isin(v, (-1, 1)).all(), "eligibility or missing answer")
        votes[arm], bills[arm] = v, b
    return votes, bills


def main(prior, base, last, root, pin):
    d, z, t, v, fees = inputs(prior, base, last, root, pin)
    votes, bills = replay(d, z, t, v, fees)
    masks = sel.scopes(z, t)
    budget = {k: summarize(bills, masks[k]) for k in ("all", "direction", "rejected", "live", "single", "multi")}
    out = root/"blind"
    out.mkdir()
    np.savez(out/"votes.npz", ids=d["ids"], **votes)
    np.savez(out/"costs.npz", **bills)
    dump(out/"budget.json", budget)
    dump(out/"seal.json", dict(prior=LAST, selected=pin, code=digest(Path(__file__)),
         files={k: digest(out/k) for k in ("votes.npz", "costs.npz", "budget.json")}))
    for k, r in budget["all"].items():
        print(k, r)
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=4, type=Path)
    cli.add_argument("pin")
    args = cli.parse_args()
    main(*args.paths, args.pin)
