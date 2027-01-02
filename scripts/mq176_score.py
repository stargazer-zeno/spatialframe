"""Open only the frozen 609 training references and score both MQ176 models.

python -B scripts/mq176_score.py RUNS BLIND PIN NEW_DIR
Stores aggregate results and a private per-model hit mask for recounts.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, DATA
from mq30_data import plan, decode
from mq77_inputs import load
from mq77_policy import require
from mq150_data import run, same
from mq175_lock import compact
from mq176_readout import frozen
import mq176_stats as stats


def versions():
    return [digest(Path(f)) for f in (__file__, stats.__file__)]


def score(root, blind, pin, out):
    x = frozen(blind, pin)
    public, index, _, _ = plan(run(root, "16_body"))
    same(x["sha"], [public[i]["sha"] for i in x["ids"]])
    keys = [index[i]["id"] for i in x["ids"]]
    require(len(keys) == len(set(keys)) == 609, "training ids")
    gold = DATA/"train_gold.jsonl"
    ref = load(DATA/"manifest.json")["outputs"][gold.name]
    require(digest(gold) == ref, "training reference snapshot")
    with gold.open("rb") as f:
        answers = decode(f, set(keys))
    y = np.array([answers[k] for k in keys])
    report = stats.evaluate(x, y)
    out.mkdir()
    compact(out/"results.json", report)
    np.save(out/"hits.npy", x["full"] == y[:, None], allow_pickle=False)
    dump(out/"seal.json", dict(parent=pin, code=versions(), reference=ref,
              files={p.name:digest(p) for p in sorted(out.iterdir())}))
    for k in ("all", "selected", "hand", "foot", "leg"):
        s = report["scopes"][k]
        for name, row in s["models"].items():
            print(k, name, s["n"], {a:z["correct"] for a,z in row.items()}, row["R"]["vs_L"])
    print("score seal", digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "blind", "pin", "out"):
        cli.add_argument(k, type=str if k == "pin" else Path)
    score(**vars(cli.parse_args()))
