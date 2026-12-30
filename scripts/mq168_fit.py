"""Seal training-only lists and code for the MQ168 transfer.

python -B scripts/mq168_fit.py RUNS NEW_FOLDER
Only the original 214 permitted training keys are decoded. No evaluation data.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import DATA, digest, dump
from mq30_data import plan, decode
from mq77_inputs import load, seal
from mq77_policy import require
from mq150_data import run, same
from mq167_lock import frozen
from mq167_policy import strata
from mq168_policy import optimal, METHODS

TRAIN = "c074b1f74f0c046641ca80454493f812eacb7e591a03dc76202393eb903b330d"
REPORTS = Path(__file__).resolve().parents[1]/"reports"


def signature():
    scripts = Path(__file__).resolve().parent
    names = ("167_audit", "167_lock", "167_policy", "168_policy", "168_fit", "168_overlap",
             "168_replay", "168_score", "168_audit")
    files = [scripts/("mq"+k+".py") for k in names]
    files += [REPORTS/"mq168_transfer/protocol.md", REPORTS/"mq167_semantic/next.md"]
    return {p.name: digest(p) for p in files}


def fit(root, out):
    pin = signature()
    z = frozen(run(root, "167_semantic")/"blind", TRAIN)
    q, idx, _, _ = plan(run(root, "16_body"))
    same(z["sha"], [q[i]["sha"] for i in z["ids"]])
    keys = np.array([idx[i]["id"] for i in z["ids"]])
    active = z["active"]
    allowed = keys[active]
    require(len(set(keys)) == len(keys) == 609 and len(set(allowed)) == len(allowed) == 214,
            "training keys")
    path = DATA/"train_gold.jsonl"
    target = load(DATA/"manifest.json")["outputs"][path.name]
    require(digest(path) == target, "training version")
    with path.open("rb") as stream:
        gold = decode(stream, set(allowed))
    lists = {}
    for cell, mask, cols in strata(z):
        require(not np.any(mask & ~active), "outside training")
        y = np.array([gold[k] for k in keys[mask]])
        x = z["x"][mask][:, cols]
        lists[cell] = dict(learned=optimal(x, y, cols),
                           learned_s=optimal(x, y*z["full"][mask, 1], cols))
    old = load(REPORTS/"mq167_semantic/summary.json",
               "ff5ac5c53db6d702f3dc79406c198e3b4079c86557443e45d2f59fa3f8b45f25")
    audit = load(REPORTS/"mq167_semantic/audit.json",
                 "eea1b5ae6ca108adb6c0b8034131fb45e72ff46cfb1851a78514f7f2c19f409f")
    for k, v in lists.items():
        match = old["in_sample_only"]["cells"][k]
        require(v["learned"]["order"] == match["order"] and v["learned"]["hits"] == match["hits"]
                and v["learned_s"]["hits"] == audit["post_score_given_sign"]["cells"][k],
                "training re-fit")
    require(pin == signature() and digest(path) == target, "changed during fit")
    out.mkdir()
    dump(out/"lists.json", lists)
    np.savez(out/"training.npz", keys=keys, sha=z["sha"], active=active)
    dump(out/"seal.json", dict(code=pin, parent=TRAIN, answers=target, methods=METHODS,
                                files={p.name: digest(p) for p in out.iterdir()}))
    print("training", len(allowed), [sum(v[k]["hits"] for v in lists.values())
                                     for k in ("learned", "learned_s")])
    print("sealed", digest(out/"seal.json"))


def trained(folder, pin):
    meta = seal(folder, pin)
    require(meta["code"] == signature() and meta["parent"] == TRAIN
            and tuple(meta["methods"]) == METHODS and set(meta["files"]) == {"lists.json", "training.npz"},
            "training lock")
    return load(folder/"lists.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    fit(args.runs, args.out)
