"""Distill tool priorities on HICO source data only.

python -B scripts/mq69_fit.py ROOT
Store all seeds and visited row sets for offline inspection.
"""
import argparse
from pathlib import Path
import numpy as np
import mq69_data
import mq69_agent
from mq8_data import digest, dump
from mq61_score import array
from mq69_data import check, seal, KEYS
from mq69_agent import SEEDS, LEARNED, fit


def run(root):
    data, out = root/"data", root/"fit"
    check(data, mq69_data.__file__)
    out.mkdir()
    audit = {}
    for model in KEYS:
        source = array(data/(model+"_train.npz"))
        arrays = {}
        for arm in LEARNED:
            result = [fit(source, arm, seed) for seed in SEEDS]
            arrays[arm] = np.stack([v[0] for v in result])
            for key, rows in zip(("swap", "query", "replace", "conflict"),
                                 zip(*(v[1] for v in result)), strict=True):
                arrays[arm+"_"+key] = np.stack(rows)
        np.savez(out/(model+".npz"), **arrays)
        def trace(k):
            obs = arrays[k+"_query"][:, ::2]
            return [int(len(np.unique(np.sort(r), axis=0))) for r in obs]
        rec = {k: trace(k) for k in LEARNED}
        rec["path_vs_answer_max_weight_diff"] = float(abs(arrays["O"]-arrays["Y"]).max())
        audit[model] = rec
        print(model, rec)
    dump(out/"visits.json", audit)
    seal(out, __file__, agent=digest(Path(mq69_agent.__file__)), inputs=digest(data/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
