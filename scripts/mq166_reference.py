"""Fit MQ166's QA-supervised comparison on each fold's teaching rows only.

python -B scripts/mq166_reference.py RUNS BLIND PIN NEW_FOLDER
Verify the entire blind stage first. Decode only the current training whitelist.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from mq8_data import DATA, digest, dump
from mq30_data import plan, decode
from mq77_inputs import load, seal
from mq77_policy import require
from mq150_data import run, array, same
from mq166_lock import bind, frozen
from mq166_policy import features, solve, split, EPS


def whitelist(z, f, tr, te, keys):
    expected, test = split(z, f)
    same(tr, expected)
    same(te, test)
    allowed = [keys[i] for i in tr]
    require(len(set(allowed)) == len(tr) and set(allowed).isdisjoint(keys[z["fold"] == f])
            and set(allowed).isdisjoint(keys[z["branch"]]), "answer whitelist")
    return allowed


def check_inputs(root, folder, pin):
    frozen(folder, pin)
    banks = {}
    for m, current in bind(root):
        bank = array(folder/(m+".npz"))
        require(set(bank) == set(current), "observation keys")
        for name in current:
            same(bank[name], current[name])
        banks[m] = bank
    return banks


def supervised(root, folder, pin, out):
    banks = check_inputs(root, folder, pin)
    _, idx, _, _ = plan(run(root, "16_body"))
    gold = DATA/"train_gold.jsonl"
    target = load(DATA/"manifest.json")["outputs"][gold.name]
    require(digest(gold) == target, "original training file hash")
    out.mkdir()
    info = {}
    for m, z in banks.items():
        keys = np.array([idx[i]["id"] for i in z["ids"]])
        saved = array(folder/(m+"_fit.npz"))
        x = features(z["mark"], z["direct"])
        votes = z["base"].copy()
        details, records = {}, []
        for f in range(4):
            tr, te = saved[f"tr_{f}"], saved[f"te_{f}"]
            allowed = whitelist(z, f, tr, te, keys)
            with gold.open("rb") as stream:
                subset = decode(stream, set(allowed))
            y = np.array([subset[k] for k in allowed])*z["d"][tr]
            score, fit = solve(x[tr], y[:, None], x[te])
            for name in ("center", "scale"):
                same(fit[name], saved[f"full_{f}_{name}"])
            swap = score[:, 0] > EPS
            votes[te[swap]] = z["d"][te[swap]]
            for k, v in fit.items():
                details[f"{k}_{f}"] = v
            details[f"score_{f}"] = score[:, 0]
            records.append(dict(fold=f, rows=len(tr), test=len(te), changed=int(sum(swap)),
                                keys=sha256("\n".join(allowed).encode()).hexdigest()))
            del subset, y
        same(votes[~z["test"]], z["base"][~z["test"]])
        np.savez(out/(m+".npz"), votes=votes, **details)
        info[m] = records
        print(m, "fold training rows", [v["rows"] for v in records],
              "changed", int(sum(votes != z["base"])))
    frozen(folder, pin)
    require(digest(gold) == target, "changed answer source")
    dump(out/"access.json", info)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), blind=pin, training=target,
                                files={p.name: digest(p) for p in out.iterdir()}))
    print("sealed", digest(out/"seal.json"))


def reference(out, pin, parent):
    info = seal(out, pin)
    require(info["code"] == digest(Path(__file__)) and info["blind"] == parent and
            info["training"] == load(DATA/"manifest.json")["outputs"]["train_gold.jsonl"]
            and len(info["files"]) == 3, "reference version")
    return load(out/"access.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("pin")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    supervised(args.runs, args.folder, args.pin, args.out)
