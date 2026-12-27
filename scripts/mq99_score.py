"""Score sealed MQ99 decisions on the original MirrorQA training panel.

python -B scripts/mq99_score.py MQ91_RUN MQ16_RUN DECODED DECODE_SHA NEW.json
Reports only paired aggregate effects. Never fits a policy on those answers.
"""
from pathlib import Path
import sys

import numpy as np

from mq8_data import digest, dump
from mq30_data import plan, labels, LOWER
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq91_stats import compare, PARTS, SEED
from mq99_capture import READY
from mq99_design import PLAN, PREV, ARMS, code, population


def criterion(primary, checks):
    yes = dict(effect=primary["net"]*100 >= 5*primary["n"],
               interval=primary["lower_positive"], leave_group=primary["min_drop_net"] > 0,
               paint=all(checks[k]["net"] > 0 for k in ("red_first", "blue_first")),
               orientation=all(checks[k]["net"] > 0 for k in ("A_left", "A_right")))
    return dict(criteria=yes, retain_for_identification=all(yes.values()))


def sensitivity(margins, y):
    """Extrema for independent bounded per-logit errors. Both arms share fallback."""
    agreed = margins*y[:, None]
    result = {}
    for e in (.125, .25, .5, 1.):
        sure = (agreed-2*e > 1e-12).sum(0)
        possible = (agreed+2*e > 1e-12).sum(0)
        result[str(e)] = dict(net=[int(sure[0]-possible[1]), int(possible[0]-sure[1])],
                              uncertain=((abs(margins) <= 2*e+1e-12).sum(0)).tolist())
    return result


def stability(raw, values):
    def stats(axis):
        x, z = sign(values.mean(axis)).T
        return dict(agree=int(((x == z) & (x != 0)).sum()),
                    opposite=int((x*z < 0).sum()), any_tie=int((x*z == 0).sum()))
    cells = sign(values)
    flat = cells.reshape(-1, 4)
    def fixed(axis):
        products = np.prod(cells, axis=axis)
        return dict(opposite=(products < 0).sum(0).tolist(), any_tie=(products == 0).sum(0).tolist())
    return dict(A=int((raw < -1e-12).sum()), B=int((raw > 1e-12).sum()),
                all_four=int((np.abs(flat.sum(1)) == 4).sum()),
                paint_at_fixed_A=fixed(1), option_at_fixed_paint=fixed(2),
                tie=int((abs(raw) <= 1e-12).sum()), paint=stats(2), option=stats(1))


def summarize(rows, records, y, direct):
    n = len(rows)
    pair = np.array([bool(r["xy"]) for r in rows])
    h, part, linked, group = [np.array([r[k] for r in rows])
                              for k in ("h", "part", "linked", "group")]
    pred = np.array([v["vote"] for v in records])
    require(y.shape == (n,) and np.isin(y, (-1, 1)).all() and pred.shape == (n, 2)
            and np.isin(pred, (-1, 0, 1)).all(), "choices")
    require(np.all(pred[~pair] == direct[~pair, None]) and
            all(v["i"] == r["i"] and ("margin" in v) == bool(r["xy"])
                for r, v in zip(rows, records, strict=True)), "fallback or row order")
    margins, raw = [np.array([r[k] for r in records if "margin" in r]) for k in ("margin", "delta")]
    require(margins.shape == (int(pair.sum()), 2, 2, 2) and
            np.array_equal(margins, raw*np.array([1, -1])) and
            np.array_equal(sign(margins.mean((2, 3))), pred[pair]), "decision mismatch")

    def contrast(p, mask, g=linked):
        return dict(**compare(p[mask, 0], p[mask, 1], y[mask], g[mask]),
                    reference_ties=int((p[mask, 1] == 0).sum()),
                    changes=int((p[mask, 0] != p[mask, 1]).sum()))

    full = np.ones(n, bool)
    primary = contrast(pred, full)
    groups = dict(source=contrast(pred, full, group), pair=contrast(pred, pair),
                  h_positive=contrast(pred, pair & (h > 0)), h_negative=contrast(pred, pair & (h < 0)))
    groups.update({p:contrast(pred, part == p) for p in PARTS})
    checks = {}
    for k, m in (("red_first", margins[:, :, 0, :]), ("blue_first", margins[:, :, 1, :]),
                 ("A_left", margins[:, :, :, 0]), ("A_right", margins[:, :, :, 1])):
        p = pred.copy()
        p[pair] = sign(m.mean(-1))
        checks[k] = contrast(p, full)
    return dict(primary=primary, groups=groups, views=checks, gate=criterion(primary, checks),
                sensitivity=sensitivity(margins.mean((2, 3)), y[pair]),
                stability={arm:stability(raw[:, i], margins[:, i]) for i, arm in enumerate(ARMS)})


def score(root, base, decoded, pin, out):
    meta = seal(decoded, pin)
    require(meta["plan"] == PLAN and meta["ready"] == READY and meta["mq91"] == PREV and
            meta["code"] == code(("mq99_wire", "mq99_capture", "mq99_decode")), "source version")
    rows, _, _ = population(root)
    records = load(decoded/"decisions.json")
    cost = load(decoded/"cost.json")
    seal(root/"decode", PREV)
    old = load(root/"decode/decisions.json")
    require([r["i"] for r in rows] == [v["i"] for v in records] ==
            [v["i"] for v in old], "training rows")
    direct = np.asarray([d["pred"]["D"] for d in old])
    ref = plan(base)
    require(digest(base/"plan/seal.json") == load(root/"inputs/seal.json")["sources"]["mq16"],
            "training panel")
    targets = labels(ref[1], ("hand",))+labels(ref[1], LOWER)
    y = targets[[r["i"] for r in rows]]
    require(int((direct == y).sum()) == 316, "direct regression")
    result = summarize(rows, records, y, direct)
    p = result["primary"]
    require(p["groups"] == 176 and result["groups"]["source"]["groups"] == 484 and
            p["changes"] == cost["changed"] and p["net"] == p["gain"]-p["harm"] ==
            p["correct"]-p["reference"] and p["net"] == result["groups"]["pair"]["net"],
            "score audit")
    dump(out, dict(plan=PLAN, decode=pin, seed=SEED, draws=10000, cost=cost, **result))
    print(out.resolve(), "MirrorQA train X vs M", p, "gate", result["gate"], flush=True)


if __name__ == "__main__":
    root, base, decoded, pin, out = sys.argv[1:]
    score(Path(root), Path(base), Path(decoded), pin, Path(out))
