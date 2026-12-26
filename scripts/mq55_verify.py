"""Independent scalar and state-projection checks for sealed MQ55 decisions.

python -B scripts/mq55_verify.py BASE INPUT OLD MQ54 T4 T8 SCORE NEW.json
Rebuild scores, verify shared fallbacks and check all primary paired intervals.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import plan, labels, LOWER
from mq46_pairs import compare
from mq53_fit import align, FITTED
from mq55_capture import MAP
from mq55_score import HISTORY


def scalar(values, h, weights):
    """Alternate loop order, stable scalar two-term log-sums and affine prediction."""
    def total(row):
        a, b = row
        return max(a, b)+math.log1p(math.exp(-abs(a-b)))
    def color(row):
        return total(row[8:10])-total(row[6:8])
    def decision(x):
        return 1 if x > 1e-12 else -1 if x < -1e-12 else 0
    raw, bbh = [], []
    wa, wb, wh, bias = weights
    for j in (0, 2):
        for group in values:
            a, b = color(group[j]), -color(group[j+1])
            raw.append(h*(a+b)/2)
            bbh.append(decision(wa*h*a+wb*h*b+wh*h+bias))
    return bbh+[decision(v) for v in raw]+[decision(raw[0]-raw[2])]


def audit(base, inputs, old, previous, full, key, score, seal, truth):
    _, ids, use, g, linked, _ = align(inputs, key, base)
    current = load(score/"results.json")["models"][key]["subsets"]["shift"]
    with np.load(score/(key+".npz"), allow_pickle=False) as archive:
        require(np.array_equal(ids, archive["ids"]), "order")
        mask = archive["dy"] != 0
        h = archive["h"]
        matrix = np.column_stack([archive[k] for k in ("B", "raw", "delta")])
    with np.load(previous/"score"/(key+".npz"), allow_pickle=False) as prior:
        require(np.array_equal(ids, prior["ids"]) and np.array_equal(h, prior["h"])
                and (matrix[~mask] == prior["B"][~mask, :1]).all(), "fallback")
    require(mask.sum() == 404 and use[mask].all() and matrix.shape == (609, 9), "eligible")
    cfg = load(old/("joint_"+key+".json"))
    folder = full/"run"
    require(digest(folder/"seal.json") == seal["captures"][key][1], "raw archive")
    verify(folder, load(folder/"seal.json")["files"])
    x = np.load(folder/"states.npy", mmap_mode="r", allow_pickle=False)
    weight = np.load(folder/"projection.npy", allow_pickle=False).astype(float)
    mismatch, maximum = 0, 0.
    with (folder/"scores.jsonl").open() as f:
        for j, (line, pos) in enumerate(zip(f, np.flatnonzero(mask), strict=True)):
            row = json.loads(line)
            i = ids[pos]
            params = cfg[base[2][i]]["bbh"]
            require(row["i"] == i and np.array_equal(scalar(row["scores"], h[pos], params),
                                                      matrix[pos]), "decision mismatch")
            new = x[j].astype(float) @ weight.T
            maximum = max(maximum, float(np.max(np.abs(new-row["scores"]))))
            mismatch += int(np.sum(matrix[pos] != scalar(new, h[pos], params)))
    require(maximum < .005, "projection drift")
    hit = (matrix[mask] == truth[ids[mask], None]).astype(int)
    totals = hit.sum(0).tolist()
    require(totals == current["correct"]["B"]+current["correct"]["raw"]+
            [current["correct"]["delta"]], "totals")
    a, b, c, d, e, f, i, j, delta = hit.T
    changes = dict(B_interaction=a-c-b+d, B_placement=a-c, raw_interaction=e-i-f+j,
                   delta_vs_raw=delta-e, delta_vs_B=delta-a)
    patterns = {}
    for k, v in changes.items():
        saved = current["effects"][k]
        for name, group in (("ci", linked), ("original_ci", g)):
            check = compare(v, group[mask])
            np.testing.assert_allclose(check["ci"], saved[name], rtol=0, atol=1e-11)
            np.testing.assert_allclose(check["pp"], saved["pp"], rtol=0, atol=1e-11)
        patterns[k] = {str(n): int((v == n).sum()) for n in range(-2, 3)}
    return dict(shift=int(mask.sum()), shared=int(sum(~mask)), state_decisions=int(hit.size),
                state_flips=mismatch, state_max_error=maximum, distribution=patterns)


def run(base, inputs, old, previous, t4, t8, score, output):
    require(digest(old/"seal.json") == FITTED and
            digest(previous/"score/seal.json") == HISTORY, "baseline")
    verify(old, load(old/"seal.json")["files"])
    verify(previous/"score", load(previous/"score/seal.json")["files"])
    seal = load(score/"seal.json")
    require(seal["layout"] == MAP and seal["history"] == HISTORY, "binding")
    for name, value in seal["config"].items():
        require(digest(Path(__file__).parent/name) == value, "score version")
    verify(score, seal["files"])
    meta = plan(base)
    truth = labels(meta[1], ("hand",))+labels(meta[1], LOWER)
    out = {}
    for key, path in (("q4", t4), ("q8", t8)):
        out[key] = audit(meta, inputs, old, previous, path, key, score, seal, truth)
        print(key, out[key], flush=True)
    dump(output, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "inputs", "old", "previous", "t4", "t8", "score", "output"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
