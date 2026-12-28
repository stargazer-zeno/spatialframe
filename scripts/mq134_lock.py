"""Bind two-model responses and tool costs to the frozen MQ134 roster.

python -B scripts/mq134_lock.py MQ66 MQ121 MQ122 MQ132 MQ133 RUN SELECTED_SHA
Verify historical controls and write private predictions and aggregate budget.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq121_score import frozen
from mq122_score import REF
from mq123_frozen import TABLE
from mq133_lock import read_locked, cost_vector
import mq134_select as select

LAST = "15f7f8220b6f163163539377564f173e571258976d96097101d72e3bcc17a0e0"
ARMS = ("M", "G", "C", "B", "Q", "D", "Qm", "Dm")
same = np.testing.assert_array_equal


def selection(root, pin):
    meta = seal(root/"selected", pin)
    require(meta["code"] == digest(Path(select.__file__)) and meta["plan"] == digest(select.PLAN)
            and meta["policy"] == digest(Path(select.policy.__file__)), "version")
    d = array(root/"selected/roster.npz")
    require(d["active"].any() and not (d["active"] & ~d["eligible"]).any(), "no new support")
    return d


def controls(d, rec, history, prior, last):
    source, locked = read_locked(prior, last/"blind", LAST)
    for k in source:
        same(d[k], source[k])
    early = frozen(history, REF)
    ix = np.argsort(early["ids"])
    for k in ("ids", "group", "sha", "part", "recover"):
        same(early[k][ix], d[k])
    low = d["part"] != "hand"
    seal(rec/"predictions", select.REC)
    masks = array(rec/"predictions/masks.npz")
    for k in ("ids", "group", "part", "sha"):
        same(d[k][low], masks[k])
    for k in ("side", "h"):
        same(early[k][ix][low], masks[k])
    old = {k: early[k+"_vote"][ix, :2] for k in ("Q", "D", "L")}
    for j, key in enumerate(("q4", "q8")):
        raw = array(rec/"predictions"/(key+".npz"))
        for k, original in (("D", "D"), ("L", "F"), ("Q", "Q")):
            same(old[k][low, j], raw[original])
    same(locked["votes"][:, 0], old["L"])
    use = d["eligible"]
    same(old["D"][use], old["L"][use])
    same(old["Q"][use & ~d["recover"]], old["D"][use & ~d["recover"]])
    base = locked["votes"][:, -1]
    fallback = use & (d["route"] != "single")
    same(base[fallback], old["Q"][fallback])
    return base, old["Q"], old["D"], locked["fees"][:, -1]


def selection_masks(d):
    m, a = d["eligible"], d["active"]
    old = m & (d["route"] != "single")
    return dict(M=np.zeros_like(m), G=a, C=d["safe"], B=a & old, Q=m, D=m, Qm=a, Dm=a)


def decide(d, base, pair, direct):
    variants = dict(Q=pair, Qm=pair, D=direct, Dm=direct)
    votes = {}
    for k, mask in selection_masks(d).items():
        require(not (mask & ~d["eligible"]).any(), "outside scope")
        votes[k] = np.where(mask[:, None], variants.get(k, d["vote"][:, None]), base)
        require(votes[k].shape == base.shape and np.isin(votes[k], (-1, 1)).all(), "prediction")
    return votes


def costs(d, base, source):
    rows = load(source/"tokenwork/table.json", TABLE)["rows"]
    fees = {r["i"]: r for r in rows}
    require(len(fees) == len(rows) == len(base) and set(fees) == set(d["ids"]), "fee alignment")
    extra = np.zeros((len(base), 3), int)
    # Baseline fees already include the original 74 detector requests and 40 crops.
    extra[d["eligible"]] = np.stack([np.ones(len(base)), d["categories"], d["index"] > 0], axis=1)[d["eligible"]]
    prev = d["eligible"] & (d["route"] != "single")
    same(base[:, 5:], extra*prev[:, None])
    text = {key: np.zeros((len(base), 3), int) for key in ("Q", "D")}
    for j in np.flatnonzero(d["eligible"]):
        i = int(d["ids"][j])
        row = dict(i=i, sha=d["sha"][j], part=d["part"][j])
        kind = "restored" if d["alt"][j] else "direct"
        text["Q"][j] = cost_vector(row, fees[i], kind)
        text["D"][j] = cost_vector(row, fees[i], "direct")
    same(text["Q"][prev], base[prev, :3])
    book = {}
    for k, use in selection_masks(d).items():
        out = base.copy()
        out[use, :3] = text[k[0]][use] if k[0] in text else 0
        scan = d["eligible"].copy()
        if k == "D":
            scan[:] = False
        elif k in ("M", "B"):
            scan = prev
        if k in ("G", "C", "Qm", "Dm"):
            scan &= prev | d["allowed"]
            require(not (use & ~scan).any(), "unpaid crop")
        out[:, 5:] = extra*scan[:, None]
        book[k] = out
    full = book["G"].copy()
    full[:, 5:] = extra
    book["G_all_requests"] = full
    return book


def summary(votes, book, mask):
    names = ("inputs", "q4", "q8", "frame_poses", "depth_views", "detection_images",
             "detection_categories", "crop_poses")
    return {k: dict(**dict(zip(names, fees[mask].sum(0).tolist())),
                    changed=(votes.get(k, votes["G"])[mask] != votes["M"][mask]).sum(0).tolist())
            for k, fees in book.items()}


def main(rec, history, source, prior, last, root, pin):
    d = selection(root, pin)
    base, pair, direct, prev = controls(d, rec, history, prior, last)
    votes = decide(d, base, pair, direct)
    book = costs(d, prev, source)
    scopes = dict(all=np.ones(len(base), bool), eligible=d["eligible"], active=d["active"],
                  single=d["eligible"] & (d["route"] == "single"))
    budget = {k: summary(votes, book, m) for k, m in scopes.items()}
    out = root/"blind"
    out.mkdir()
    np.savez(out/"votes.npz", ids=d["ids"], **votes)
    np.savez(out/"charges.npz", **book)
    dump(out/"budget.json", budget)
    dump(out/"seal.json", dict(selected=pin, history=REF, prior=LAST, table=TABLE, code=digest(Path(__file__)),
         files={k: digest(out/k) for k in ("votes.npz", "charges.npz", "budget.json")}))
    for k, v in budget["all"].items():
        print(k, v)
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=6, type=Path)
    parser.add_argument("pin")
    args = parser.parse_args()
    main(*args.paths, args.pin)
