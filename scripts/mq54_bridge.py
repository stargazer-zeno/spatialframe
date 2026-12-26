"""After-score MQ54 audit of historical H, native logits and uncalibrated markers.

python -B scripts/mq54_bridge.py BASE ARCHIVE MQ30_FIT FIRST SECOND PRIOR
    LOWER_DATA LOWER_RESPONSE HAND_DATA HAND_RESPONSE INPUT SCORE NEW.json
The new native and historical trained readouts have different meanings.
The uncalibrated interaction is descriptive, outside the registered gate.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import plan, labels, LOWER
from mq34_joint import frozen
from mq49_cross import PINS, inputs
from mq53_fit import align, WIDTH
from mq54_score import intervals


def bridge(raw, native, trained, marker, scores, y, group, linked, use):
    """All readout checks are on rows with two markers only."""
    d = scores["H"][:, 0]
    calibrated = scores["B"][:, 0]
    require(np.array_equal(trained[~use], d[~use]), "fallback mismatch")
    def audit(a, b):
        return dict(n=int(use.sum()), correct=int((a[use] == y[use]).sum()),
                    different=int((a[use] != b[use]).sum()))
    hit = {k: (s == y[:, None]).astype(float) for k, s in scores.items()}
    changes = {k: v[:, 0]-v[:, 1] for k, v in hit.items()}
    pairs = {"raw_minus_"+k: changes["raw"]-changes[k] for k in ("H", "E")}
    pairs["B_vs_trained"] = (calibrated == y).astype(float)-(trained == y)
    pairs["raw_vs_trained"] = hit["raw"][:, 0]-(trained == y)
    pairs["raw_vs_direct"] = hit["raw"][:, 0]-hit["H"][:, 0]
    pairs["retest_native"] = hit["H"][:, 0]-np.where(use, native == y, trained == y)
    return dict(trained_vs_current=audit(trained, d), native30_vs_current=audit(native, d),
                native48_vs_current=audit(raw, d), marker48_vs_current=audit(marker, scores["raw"][:, 0]),
                contrasts=intervals(pairs, group, linked))


def run(base, archive, old, first, second, prior, lower_data, lower_response, hand_data,
        hand_response, bank, score, output):
    meta = plan(base)
    public, idx = meta[:2]
    verify(score, load(score/"seal.json")["files"])
    obs = {k: {} for k in WIDTH}
    for kind, scene, capture, response in (("lower", "frame", lower_data, lower_response),
                                             ("hand", "original", hand_data, hand_response)):
        blind = response/"blind"
        require(digest(blind/"seal.json") == PINS[kind], "MQ48 seal")
        name, (order, data) = inputs(blind, base, archive, public, idx,
            [capture, response/"q4", response/"q8"], [first, second] if kind == "lower" else None,
            prior if kind == "hand" else None)
        require(name == kind, "branch")
        for k in WIDTH:
            a, u, h = data[k][scene]
            for i, v, m, side in zip(order, a, u, h, strict=True):
                require(i not in obs[k], "duplicate row")
                obs[k][i] = [sign(v.mean()), sign(m.mean())*side, side]
    truth = labels(idx, ("hand",))+labels(idx, LOWER)
    result = {}
    for k in WIDTH:
        _, ids, use, group, linked, _ = align(bank, k, meta)
        require(set(ids) == set(obs[k]), "cross-run ids")
        saved, _ = frozen(old, k)
        ix = np.searchsorted(saved["index"], ids)
        require(np.array_equal(saved["index"][ix], ids), "MQ30 order")
        with np.load(old/(k+".npz"), allow_pickle=False) as f:
            native = sign(f["native"][ix].mean(1))
        trained = sign(saved["H"][ix].mean(1))
        raw, marker, h = np.array([obs[k][i] for i in ids]).T
        with np.load(score/(k+".npz"), allow_pickle=False) as f:
            require(np.array_equal(ids, f["ids"]) and np.array_equal(h, f["h"]), "alignment")
            scores = {a: f[a] for a in ("H", "B", "E", "raw")}
        result[k] = bridge(raw, native, trained, marker, scores, truth[ids], group, linked, use)
        print(k, result[k]["native48_vs_current"], result[k]["marker48_vs_current"])
    dump(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "archive", "old", "first", "second", "prior", "lower_data", "lower_response",
                "hand_data", "hand_response", "bank", "score", "output"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
