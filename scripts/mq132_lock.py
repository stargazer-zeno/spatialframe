"""Bind the MQ121 and MQ131 single-image votes to the sorted MQ132 panel.

python -B scripts/mq132_lock.py MQ121 MQ131 RUN SELECTION_SHA
No training answers. Only the aggregate calls and changes are public.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq121_score import frozen as old_votes
from mq122_score import REF
from mq131_score import frozen as new_votes
import mq132_select as selection

AUDIT = "1df63cd60221cd3b29b6c9d7a90b16b95a6d2235674661543ce540e24d4c6fd9"
ARMS = ("H", "L", "M", "E", "W", "DW", "RE")
same = np.testing.assert_array_equal


def replace(base, other, mask):
    require(mask.shape == (len(base),) and mask.dtype == bool and base.shape == other.shape,
            "predeclared mask")
    return np.where(mask[:, None], other, base)


def main(history, last, root, pin):
    meta = seal(root/"selected", pin)
    require(meta["code"] == digest(Path(selection.__file__)) and
            meta["plan"] == digest(selection.PLAN), "roster version")
    d = array(root/"selected/roster.npz")
    early = old_votes(history, REF)
    later, budget = new_votes(last, AUDIT)
    for key in ("ids", "group", "sha", "part"):
        same(early[key], later[key])
    order = np.argsort(later["ids"])
    for key in ("ids", "group", "sha", "part", *selection.LISTS):
        same(later[key][order], d[key])
    same(early["D_vote"][:, :2], later["H"])
    no_pair = early["h"] == 0
    same(early["L_vote"][no_pair, :2], later["H"][no_pair])
    values = {k: later[k][order] for k in ("M", "H", "E", "W")}
    values["L"] = early["L_vote"][order, :2]
    values["DW"] = replace(values["M"], values["W"], d["D"])
    values["RE"] = replace(values["M"], values["E"], d["R"])
    same(values["M"][d["D"]], values["H"][d["D"]])
    for a in ARMS:
        require(values[a].shape == (609, 2) and np.isin(values[a], (-1, 0, 1)).all(), "prediction")
    costs = dict(M=budget["M"], DW=budget["D"]["W"], RE=budget["R"]["E"],
                 L=dict(inputs=2*len(order)))
    costs.update({k: budget["All"][k] for k in ("H", "W", "E")})
    report = {k: dict(**costs[k], changed_from_M=(values[k] != values["M"]).sum(0).tolist(),
                      unanswered=(values[k] == 0).sum(0).tolist()) for k in ARMS}
    out = root/"blind"
    out.mkdir()
    np.savez(out/"votes.npz", ids=d["ids"], **values)
    dump(out/"calls.json", report)
    dump(out/"seal.json", dict(selected=pin, code=digest(Path(__file__)), history=REF, audit=AUDIT,
         files={k: digest(out/k) for k in ("votes.npz", "calls.json")}))
    print(report["DW"], report["RE"], digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=3, type=Path)
    parser.add_argument("pin")
    args = parser.parse_args()
    main(*args.paths, args.pin)
