"""Evaluate the prelocked MQ165 concordances using prior model outputs only.

python -B scripts/mq165_score.py FOLDER PIN NEW.json
No visual QA correctness or human reference information is loaded here.
"""
import argparse
from pathlib import Path
from mq8_data import dump, digest
from mq77_inputs import MODELS
from mq77_policy import require
from mq150_data import array, same
from mq165_inputs import PANELS
from mq165_lock import variants, frozen
from mq165_stats import comparisons, describe, coverage, signals, SEED, DRAWS


def score(folder, pin, target):
    reference = frozen(folder, pin)
    results = {p: {} for p in PANELS}
    for i, panel in enumerate(PANELS):
        for j, model in enumerate(MODELS):
            z = array(folder/(panel+"_"+model+".npz"))
            g, repeat, _, _ = signals(z, z["h"], z["a"])
            same(z["primary"], g)
            same(z["T"], g[:, 2])
            res = {}
            for k, (tag, cells) in enumerate(variants(z)):
                require(reference[panel][model][tag] == coverage(cells, z["source"], z["cluster"]),
                        "unplanned grouping")
                res[tag] = comparisons(z["d"].mean(1), g, cells, z["topic"], i*4+j*2+k)
                print(panel, model, tag, res[tag]["score"] if res[tag] else "no matched cases")
                if tag == "matched":
                    res["all"] = describe(z["d"], g, repeat, cells)
            results[panel][model] = res
    frozen(folder, pin)
    dump(target, dict(pin=pin, code=digest(Path(__file__)), seed=SEED, draws=DRAWS,
                      panels=results, evidence_verified=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("pin")
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    score(args.folder, args.pin, args.target)
