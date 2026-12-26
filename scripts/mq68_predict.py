"""Freeze MQ68 dual-location choices without using answers.

python -B scripts/mq68_predict.py BASE MQ67 ROOT
Use the MQ16 and MQ67 archives. Outputs private predictions and their seal.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq16_fit import require, load
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import plan
from mq61_score import array

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq68_pool/protocol.md"
PIN = "ff1c88805a21bff5bd0a0fccc5f5dcdc3fc7e45b01fc47139e2174632ed22414"
PART = ("hand", "foot", "leg")
COST = dict(A=2, Q=4, T=4, V=4, I=8, U=8, Z=8, B=2, D=2)


def donors(part, linked, photo):
    require(part.shape == linked.shape == photo.shape and np.isin(part, PART).all(), "metadata")
    result = np.empty(len(part), int)
    for label in PART:
        ix = np.flatnonzero(part == label)
        ix = ix[np.argsort(linked[ix], kind="stable")]
        result[ix] = np.roll(ix, -(len(ix)//2))
    require(np.all(linked != linked[result]) and np.all(photo != photo[result]), "shared donor")
    return result


def choose(x, donor):
    require(x.shape == (len(donor), 4) and np.isfinite(x).all(), "observations")
    a, b, c, d = x.T
    q, t = a-b, c-d
    vals = dict(A=a, Q=q, T=t, V=(a+c)/2, I=(q-t)/2, U=(q+t)/2, Z=(q+t[donor])/2)
    return {k: sign(v).astype(np.int8) for k, v in vals.items()}


def build(bank, public, parts):
    use, ids = bank["use"], bank["ids"]
    require(len(set(ids)) == len(use) == 609 and use.dtype == bool and use.sum() == 399,
            "coverage")
    sub = ids[use]
    p = bank["part"]
    require(np.array_equal(p, parts[sub]), "part")
    src = donors(p, bank["linked"], np.array([public[i]["sha"] for i in sub]))
    pred = choose(bank["matrix"], src)
    require(np.array_equal(pred["A"], bank["base"][use]), "drift")
    out = dict(ids=ids, use=use, part=p, linked=bank["linked"], donor=src)
    for k in COST:
        v = bank["base"].copy()
        v[use] = bank[{"B": "B", "D": "direct"}[k]][use] if k in ("B", "D") else pred[k]
        out[k] = v
    return out


def run(base, previous, root):
    folder = previous/"predictions"
    require(digest(folder/"seal.json") == PIN, "wrong MQ67")
    verify(folder, load(folder/"seal.json")["files"])
    public, _, _, parts = plan(base)
    out = root/"predictions"
    out.mkdir()
    for k in ("q4", "q8"):
        bank = build(array(folder/(k+".npz")), public, parts)
        np.savez(out/(k+".npz"), **bank)
        print(k, len(bank["ids"]), int(bank["use"].sum()), len(set(bank["linked"])))
    dump(out/"seal.json", dict(previous=PIN, code=digest(Path(__file__)), protocol=digest(PROTOCOL),
                               files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "previous", "root"):
        cli.add_argument(field, type=Path)
    run(**vars(cli.parse_args()))
