"""Score the MQ175 allocation once on the 609 historical training IDs.

python -B scripts/mq175_score.py RUNS BLIND PIN NEW_DIR
The score directory retains private hit masks and aggregate results.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, DATA
from mq30_data import plan, decode
from mq77_inputs import load
from mq77_policy import require
from mq150_data import run, same
from mq175_lock import frozen, compact
import mq175_stats as stats


def scoring_code():
    return [digest(Path(f)) for f in (__file__, stats.__file__)]


def score(root, blind, pin, out):
    x, _, v, _, _ = frozen(blind, pin)
    public, index, _, _ = plan(run(root, "16_body"))
    same(x["sha"], [public[i]["sha"] for i in x["ids"]])
    keys = [index[i]["id"] for i in x["ids"]]
    require(len(set(keys)) == len(keys) == 609, "training roster")
    path = DATA/"train_gold.jsonl"
    sha = load(DATA/"manifest.json")["outputs"][path.name]
    require(digest(path) == sha, "reference snapshot")
    with path.open("rb") as stream:
        ref = decode(stream, set(keys))
    y = np.array([ref[k] for k in keys])
    result = stats.effects(x, v, y)
    for key, expected in (("Full", [483, 488, 476, 68, 67]),
                          ("raw_D", [373, 349, 316, 63, 56]),
                          ("raw_X", [430, 425, 414, 52, 50]),
                          ("raw_L", [430, 425, 408, 55, 53])):
        z = result["totals"][key]
        same(z["correct"] + [z["missed"], z["wrong"]], expected)
    out.mkdir()
    compact(out/"results.json", result)
    np.save(out/"hit.npy", v["Full"][:, 0] == y[:, None], allow_pickle=False)
    dump(out/"seal.json", dict(parent=pin, reference=sha, code=scoring_code(),
         files={f.name: digest(f) for f in sorted(out.iterdir())}))
    for k in ("Full", "raw_X", "X_sync2", "X_stagger2", "X_all", "L_same", "L_mixed"):
        print(k, result["totals"][k])
    print("primary", result["contrasts"]["X_stagger2"]["majority"])
    print("score seal", digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("blind", type=Path)
    parser.add_argument("pin")
    parser.add_argument("out", type=Path)
    score(**vars(parser.parse_args()))
