"""Post-score descriptive balance of assigned labels, no policy changes.

python -B scripts/mq84_labels.py MQ16 MQ58 MQ60 MQ61 MQ83 DATA BLIND RESULTS_JSON NEW_JSON
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import dump, digest
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq83_score import targets, BLIND
from mq84_views import PANELS, requests, PROTOCOL
from mq84_capture import DATA

NOTE = "d96f5b05a74e8499ade3210e5bf5cdb2658223db964e940f330d09abd523980c"


def summarize(alpha, hand, pred, y):
    require(alpha.shape == hand.shape == y.shape and np.isin([alpha, hand, y], [-1, 1]).all(),
            "directions")
    n, l = pred["N"] == y, pred["L"] == y
    def row(mask):
        gain = int(sum(mask & n & ~l))
        harm = int(sum(mask & ~n & l))
        return dict(n=int(mask.sum()), gain=gain, harm=harm, net=gain-harm)
    flip = pred["E"] != pred["X"]
    return dict(total=row(np.ones_like(hand, bool)), swap=int(flip.sum()),
                swap_right_label=int(sum(flip & (y == 1))), swap_E_right=int(sum(flip & (pred["E"] == 1))),
                screen_right=row(alpha == 1), screen_left=row(alpha == -1),
                body_right=row(alpha*hand == 1), body_left=row(alpha*hand == -1),
                agrees=row(alpha*hand == y), differs=row(alpha*hand != y))


def run(base, mid, last, old, archive, data, blind, scores, out):
    seal(data, DATA)
    seal(archive/"blind", BLIND)
    note = PROTOCOL.with_name("labels.md")
    require(digest(note) == NOTE, "audit version")
    result = load(scores)
    seal(blind, result["predictions"])
    gold = targets(base, mid, last, old, archive/"blind")
    rows = load(data/"views.json")
    report = {}
    for name in PANELS:
        subset = [r for r in rows if r["panel"] == name]
        slots = []
        for r in subset:
            views, stamps = requests(r)
            require(stamps == r["stamps"], "stamp mismatch")
            code = [s for s, (_, text) in enumerate(views["N"])
                    if "Red marks the person's alpha hand." in text]
            require(len(code) == 1, "one label")
            slots.append(2*code[0]-1)
        for k in MODELS:
            d = array(blind/f"{name}_{k}.npz")
            ids = d["rows"]
            np.testing.assert_array_equal([r["i"] for r in subset], ids)
            z = summarize(np.array(slots), d["h"], {a: d[a][ids] for a in "LENX"}, gold[name][ids])
            contrasts = result["panels"][name][k]["contrasts"]
            require(z["total"]["net"] == -contrasts["LN"]["net"]
                    and z["swap"] == contrasts["EX"]["changed"], "full denominator")
            report.setdefault(name, {})[k] = z
            print(name, k, z)
    dump(out, dict(results=digest(scores), protocol=NOTE, panels=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=9)
    run(*parser.parse_args().paths)
