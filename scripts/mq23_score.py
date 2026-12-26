"""Grade frozen training predictions against train labels and verify MQ8.

Usage: python -B scripts/mq23_score.py MAIN MQ8 TRANSFER NEW.json.
Only emits aggregate paired differences. This runner never fits a model.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from mq8_data import DATA, checked, digest, dump
from mq8_read import targets
from mq23_arms import SEED
from mq23_transfer import verify, sources, PREDICTIONS, load_fit

PRIOR = Path("reports/mirrorqa_evidence/metrics.json")
CONTROL = ("original", "pretrained", "hard_tool", "reverse_screen", "screen")
PRIMARY = "body_bal"


def paired(main, base, samples):
    gain = main.astype(int) - base.astype(int)
    limits = np.percentile(gain[samples].mean(1)*100, [2.5, 97.5]).tolist()
    return dict(fixed=int((gain == 1).sum()), broken=int((gain == -1).sum()),
                pp=float(gain.mean()*100), ci=limits)


def compare(items, y, prior):
    covered, core, held = [np.array([r[key] for r in items]) for key in ("covered", "core", "held")]
    assert len(y) == len(items) == 264 and covered.sum() == 200 and not (core & ~covered).any()
    keys = sorted(items[0]["prediction"])
    matrix = np.array([[r["prediction"][k] for k in keys] for r in items])
    assert np.isin(matrix, [0, 1]).all() and (matrix[~covered] == matrix[~covered, :1]).all()
    hits = {k: v == y for k, v in zip(keys, matrix.T)}
    for k in CONTROL:
        expected = prior[k] if k == "original" else prior[k]["all"]
        if hits[k].sum() != expected["k"] or len(y) != expected["n"]:
            raise ValueError("historical baseline drift: "+k)
    samples = np.random.default_rng(SEED).integers(len(y), size=(10000, len(y)))
    contrasts = {k: paired(hits[PRIMARY], v, samples) for k, v in hits.items() if k != PRIMARY}
    masks = dict(all=np.ones(len(y), bool), held=held, covered=covered, core=core,
                 fallback=covered & ~core, uncovered=~covered, held_core=held & core)
    counts = {name: dict(n=int(mask.sum()), hits={k: int(v[mask].sum()) for k, v in hits.items()})
              for name, mask in masks.items()}
    return dict(counts=counts, versus=contrasts, passed=passes(contrasts, counts["held"]))


def passes(contrasts, held):
    return bool(held["n"] and all(
        v["pp"] >= 3 and v["ci"][0] > 0 and held["hits"][PRIMARY] >= held["hits"][k]
        for k, v in contrasts.items()))


def run(main, archive, transfer, output):
    if not __debug__:
        raise RuntimeError("run without -O")
    verify(archive, PREDICTIONS)
    load_fit(main)
    seal = json.loads((transfer/"seal.json").read_bytes())
    if (seal["inputs"] != PREDICTIONS or seal["model"] != digest(main/"summary.json")
            or seal["code"] != sources()):
        raise ValueError("incompatible predictions")
    verify(transfer, seal["files"])
    prior = json.loads(PRIOR.read_bytes())
    rows = checked(archive, "public.jsonl", "inputs.seal.json")
    preds = {b: checked(transfer, b+".jsonl", "seal.json") for b in ("q4", "q8")}
    assert all([r["id"] for r in records] == [r["id"] for r in rows] for records in preds.values())
    assert all(all(a[k] == b[k] for k in ("held", "core", "covered"))
               for a, b in zip(preds["q4"], preds["q8"]))
    y = targets(rows, DATA)
    assert (y == 0).sum() == prior["left"] == 117
    result = {b: compare(records, y, prior[b]["base"]) for b, records in preds.items()}
    passed = all(r["passed"] for r in result.values())
    dump(output, dict(**result, passed=passed, seed=SEED, draws=10000,
                      code=digest(Path(__file__)), prior=digest(PRIOR), model=seal["model"],
                      primary=PRIMARY))
    for k, r in result.items():
        print(k, r["counts"]["all"], r["versus"]["hard_tool"])
    print("passed", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("main", "archive", "transfer", "output"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
