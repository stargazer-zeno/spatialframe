"""Bind the new seven observations to old predictions and seal all decisions.

python -B scripts/mq115_decode.py RUN VIEW_PIN Q4_PIN Q8_PIN NEW
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump, read
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require, order, sign
import mq115_capture as cap
import mq115_track as track

MAIN = ("P", "T", "A", "X", "GA", "GT", "GX")
DIRECT = ("Q", "T_D", "A_D", "X_D")
ARMS = ("K", "S", "V")+MAIN+DIRECT


def routes(d):
    """A selected pair replaces the fallback. Only S has zero visual calls."""
    empty = np.zeros(len(d["ids"]), bool)
    one = d["side"] != 0
    q = d["question"]
    out = dict(K=(empty, empty), S=(empty, one), V=(q & ~one, one))
    for arm in MAIN+DIRECT:
        select = d["use_"+("Q" if arm == "P" else arm.split("_")[0])]
        out[arm] = select, one & ~select if arm in MAIN else empty
    return out


def policies(d, key, scores):
    pool = d["track"] | d["question"]
    novel = pool & ~d["question"]
    require(len(scores) == sum(novel) and (d["gap"][pool]).all(), "union")
    votes = np.zeros(len(pool), int)
    votes[d["question"]] = d[key+"Q"][d["question"]]
    votes[novel] = sign(order(scores).mean(1))*d["order"][novel]
    require(np.all(np.abs(votes[pool]) == 1), "missing answer")
    p, budget = {}, {}
    for arm, (choose, single) in routes(d).items():
        require(not (choose & single).any() and not (choose & ~pool).any()
                and not (single & ~d["gap"]).any(), "invalid route")
        p[arm] = np.where(choose, votes, np.where(single, d["side"], d[key+"K"]))
        direct = d["gap"] & ~(choose | single)
        require(not d[key+"more"][d["gap"]].any(), "extra input")
        total = sum(~d["gap"])+sum(d[key+"more"])+2*(sum(choose)+sum(direct))
        budget[arm] = dict(pair=int(sum(choose)), single=int(sum(single)),
                           direct=int(sum(direct)), inputs=int(total))
    for arm in ("Q", "S", "P", "V"):
        np.testing.assert_array_equal(p[arm][d["gap"]], d[key+arm][d["gap"]])
    for arm in ("A", "T", "X"):
        require(budget[arm] == budget["G"+arm], "matched cost")
    return p, votes, budget


def capture(path, key, pin, views, rows):
    meta = seal(path, pin)
    require(meta["key"] == key and meta["views"] == views and
            meta["code"] == digest(Path(cap.__file__)) and
            meta["plan"] == digest(track.PLAN), "capture")
    scores = read(path/"scores.jsonl")
    repeat = load(path/"repeat.json")
    for col in ("scores", "tokens", "stamps"):
        require(repeat[col] == scores[0][col], "repeat")
    for a, b in zip(scores, rows, strict=True):
        require(a["i"] == b["i"] and a["stamps"] == b["stamps"], "photo")
    return np.array([r["scores"] for r in scores])


def run(root, views, q4, q8, out):
    meta = seal(root/"views", views)
    require(meta["code"] == digest(Path(track.__file__)) and
            meta["protocol"] == digest(track.PLAN), "version")
    d = array(root/"views/history.npz")
    rows = load(root/"views/views.json")
    np.testing.assert_array_equal(d["ids"][d["track"] & ~d["question"]], [r["i"] for r in rows])
    record = {}
    for key, pin in zip(MODELS, (q4, q8), strict=True):
        z = capture(root/(key+"_raw"), key, pin, views, rows)
        p, d[key+"votes"], budget = policies(d, key, z)
        d.update({key+"_"+name: v for name, v in p.items()})
        changes = {}
        for a, b in (("A", "P"), ("A", "T"), ("A", "K"), ("T", "P"), ("X", "P")):
            v = p[a] != p[b]
            changes[a+"_vs_"+b] = [int(sum(v)), len(set(d["group"][v]))]
        record[key] = dict(changes=changes, budget=budget)
        print(key, changes)
    out.mkdir()
    np.savez(out/"decisions.npz", **d)
    dump(out/"support.json", record)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), plan=digest(track.PLAN),
         views=views, q4=q4, q8=q8, files={p.name: digest(p) for p in out.iterdir()}))
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "views", "q4", "q8", "out"):
        parser.add_argument(name, type=Path if name in ("root", "out") else str)
    run(*vars(parser.parse_args()).values())
