"""Fixed comparisons for MQ168. Called by fit, transfer and score.

The training list receives only measurement signs and training targets.
At inference the question supplies the full rule, and optionally its direction.
"""
import numpy as np
from mq77_policy import require
from mq167_policy import NAMES, apply, solve
from mq167_audit import exhaustive

OTHERS = ("ordered_s", "ordered", "specific", "learned", "learned_s")
METHODS = ("Full",) + OTHERS


def optimal(x, y, cols):
    hits, rules = solve(x, y)
    alt, order = exhaustive(x, y)
    require(hits == alt and rules == tuple(order), "order or tie mismatch")
    return dict(n=len(y), hits=hits, order=[[NAMES[cols[j]], s] for j, s in rules])


def predict(x, field, direction, cell, lists):
    """x has eight body-side votes, zero for unavailable. No reference access."""
    x = np.asarray(x, int)
    depth = cell.startswith("depth_")
    require(x.shape == (len(NAMES),) and np.isin(x, (-1, 0, 1)).all()
            and direction in (-1, 1) and (x[0] != 0) == depth
            and (field == "camera") == depth, "vote domain")
    cols = np.arange(int(not depth), len(NAMES))
    j = NAMES.index(field)
    require(x[j] != 0, "no semantic evidence")
    first = int(np.flatnonzero(x)[0])
    selected = {"Full": (j, direction), "ordered_s": (first, direction),
                "ordered": (first, 1), "specific": (j, 1)}
    for key in ("learned", "learned_s"):
        rules = [(NAMES.index(k)-int(not depth), s) for k, s in lists[cell][key]["order"]]
        a, sign, _ = apply(x[None, cols], rules)[0]
        require(a >= 0, "no fixed vote")
        selected[key] = (cols[a], sign*(direction if key == "learned_s" else 1))
    return np.array([[c, s, x[c]*s] for c, s in (selected[k] for k in METHODS)], int)


def encode(rows, original, live, votes):
    """Preserve original order and blank letters for all non-replaced positions."""
    from mq139_native import as_letter
    require(len(rows) == len(live) == len(votes) and len({r["key"] for r in rows}) == len(rows)
            and all(len(r["options"]) in (2, 4) for r in rows), "ordered roster")
    out, before = [], []
    for r, use, vote in zip(rows, live, votes, strict=True):
        opts = r["options"]
        if use:
            require(len(opts) == 2 and [v[2:].strip() for v in opts] == ["Left", "Right"]
                    and vote in (-1, 1), "side order or blank")
        else:
            require(vote == 0, "vote outside coverage")
        for shift in range(len(opts)):
            ref = original["circular"][len(out)]
            require(ref["id"] == r["key"] and ref["shift"] == shift and
                    type(ref["shift"]) is int and ref["prediction"] in ("", *"ABCD"[:len(opts)]),
                    "submission row")
            new = dict(ref, prediction=as_letter(opts, shift, vote)) if use else dict(ref)
            out.append(new)
            if shift == 0:
                require(original["original"][len(before)] == ref, "shift zero mismatch")
                before.append(new)
    require(len(original["original"]) == len(before) and len(original["circular"]) == len(out),
            "trailing records")
    return dict(original=before, circular=out)
