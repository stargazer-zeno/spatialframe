"""Bound what MQ39 single-hand recovery could change in the historical replay.

mq43_scope.py MQ16 MQ8 MQ37_RUN HISTORY NEW.json
Descriptive audit after prediction sealing. No inference or new labels.
"""
import sys
from pathlib import Path
import numpy as np

from mq8_data import dump
from mq16_fit import require
from mq30_data import plan, labels
from mq39_inputs import rows
from mq39_track import state_of, link
from mq43_score import validate_seal, read


def run(base, archive, prior, history, out):
    require(validate_seal(history) == "history", "archive only")
    _, idx, _, _ = plan(base)
    items = rows(base, archive, prior, "full")
    ids = np.array([i for i, *_ in items])
    bundle = read(history, "history", ids)
    y = labels(idx, ("hand",))[ids]
    state = np.array([state_of(a, im["size"]) for _, im, a, _ in items])
    enough = np.array([link(a, a, im["size"])["status"] != "insufficient"
                       for _, im, a, _ in items])
    possible = (abs(state) == 1) & enough
    results, errors = {}, {}
    for k, b in bundle.items():
        d = b["original"]
        hit = d["M"] == y[:, None]
        wrong = errors[k] = ~hit.any(1)
        require(not (hit[abs(state) == 1].any(1) ^ hit[abs(state) == 1].all(1)).any(), "fallback")
        for rule in ("stream", "color"):
            require(not (d[rule][wrong] == y[wrong, None]).any(), "unexpected reversal")
        results[k] = dict(stable_errors=int(wrong.sum()), eligible_errors=int((possible & wrong).sum()),
                          eligible_correct=int((possible & hit.all(1)).sum()),
                          outside=int((~possible & wrong).sum()),
                          both_detected=int((wrong & (state == 3)).sum()),
                          other_fallback=int((wrong & np.isin(state, (0, 2))).sum()))
    shared = errors["q4"] & errors["q8"]
    result = dict(eligible=int(possible.sum()), single=int((abs(state) == 1).sum()),
                  shared=int(shared.sum()), shared_eligible=int((possible & shared).sum()), models=results)
    dump(out, result)
    print(result)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
