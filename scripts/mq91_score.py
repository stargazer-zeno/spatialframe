"""Score sealed MQ91 treatments on training labels and compare identical donors.

python -B scripts/mq91_score.py BASE INPUTS MQ53_INPUT MQ55 MQ67 DECODE PIN NEW
Aggregates scores, sensitivities and the frozen go/no-go test for the report.
"""
from pathlib import Path
import argparse
import numpy as np

from mq8_data import dump, digest
from mq30_data import plan, labels, LOWER
from mq77_inputs import seal, load
from mq77_policy import require
from mq91_capture import design, PLAN, INPUTS
from mq91_inputs import pinned, HISTORY
from mq91_views import active, SHIFTS
from mq91_stats import SEED, PARTS, interval, compare, factorial, contrasts, decision
from mq53_fit import align
import mq91_decode

CHECK = "638f6e7d8fe8dca66d40ebd9fcaa5fb1175631d39e299a63fca5e673fd015ea1"
SPEC = Path(__file__).resolve().parents[1]/"reports/mq91_internvl/verification.md"


def merged(group, other):
    """Join both donor graphs on the complete 609, then select identical questions."""
    require(len(group) == len(other), "connectedness")
    result = np.array(group, copy=True)
    for k in np.unique(other):
        nodes = np.unique(result[other == k])
        result[np.isin(result, nodes)] = nodes.min()
    return result


def historical(prev, trust, ids, use, same, group, y, new, q8linked):
    tables = {}
    other = merged(group, q8linked)
    for key in ("q4", "q8"):
        p = pinned(prev/"score", HISTORY["mq55"], key+".npz")
        q = pinned(trust/"predictions", HISTORY["mq67"], key+".npz")
        with np.load(p) as hist, np.load(q) as meta:
            for tab in (hist, meta):
                np.testing.assert_array_equal(tab["ids"], ids)
            np.testing.assert_array_equal(use, meta["use"])
            np.testing.assert_array_equal(np.sign(meta["matrix"]), hist["raw"][use])
            if key == "q4":
                np.testing.assert_array_equal(meta["linked"], group[use])
            else:
                np.testing.assert_array_equal(meta["linked"], q8linked[use])
            tables[key] = hist["raw"][same]
    tables["internvl"] = new[same]
    return {k: factorial(p, y[same], other[same]) for k, p in tables.items()}


def matrices(rows, ans):
    require(len(rows) == len(ans) and all(a["i"] == r["i"] for a, r in zip(ans, rows)), "order")
    out = {k: np.array([a["pred"][k] for a in ans]) for k in ("LQ", "EQ", "NQ", "fixed", "D")}
    for k in "LE":
        out[k] = np.array([[a["pred"].get(k+s, 0) for s in SHIFTS] for a in ans])
        out[k+"_scale"] = np.array([[np.mean(a["strength"].get(k+s, [0, 0]))
                                     for s in SHIFTS] for a in ans])
    out["D_scale"] = np.array([np.mean(a["strength"]["D"]) for a in ans])
    return out


def full(data, y, g, mask):
    result = {}
    for l, r in (("LQ", "D"), ("EQ", "D"), ("NQ", "D"), ("EQ", "LQ"), ("NQ", "LQ"),
                 ("EQ", "NQ"), ("LQ", "fixed")):
        result[l.rstrip("Q")+"_"+r.rstrip("Q")] = compare(data[l][mask], data[r][mask], y[mask], g[mask])
    return result


def main(data, y, g, ix):
    result, diff = {}, {}
    for k in "LE":
        p = data[k][ix]
        result[k] = factorial(p, y[ix], g[ix])
        diff[k] = contrasts(p == y[ix, None])["interaction"]
    result["E_minus_L"] = interval(diff["E"]-diff["L"], g[ix])
    return result


def swap_stats(ans, y, ix, key):
    votes = np.array([a["votes"][key] for a, flag in zip(ans, ix) if flag], dtype=int)
    t = y[ix, None]
    return dict(n=len(votes), agree=int((votes[:, 0] == votes[:, 1]).sum()),
                both_correct=int((votes == t).all(1).sum()), both_wrong=int((votes != t).all(1).sum()),
                abstaining=int((votes == 0).any(1).sum()))


def limits(margin, y, signs, eps):
    """Signed correct-count range if every logit may change by at most eps."""
    good = margin*y[:, None] > 1e-12
    ambiguous = abs(margin) <= 2*eps+1e-12
    x = np.asarray(signs)*good
    low = np.where(ambiguous, np.minimum(0, signs), x)
    high = np.where(ambiguous, np.maximum(0, signs), x)
    return dict(low=int(low.sum()), high=int(high.sum()), sensitive=ambiguous.sum(0).tolist())


def sensitivity(data, y, pair, use):
    main = data["L_scale"][use]
    all_pairs = np.column_stack([data["L_scale"][:, 0], data["D_scale"]])[pair]
    return {str(e): dict(interaction=limits(main, y[use], [1, -1, -1, 1], e),
                         L_D=limits(all_pairs, y[pair], [1, -1], e))
            for e in (.0625, .125, .25, .5, 1.)}


def run(base, inputs, donor, prev, trust, decoded, pin, out):
    require(digest(SPEC) == CHECK, "verification plan")
    meta = seal(decoded, pin)
    require(meta["plan"] == PLAN and meta["inputs"] == INPUTS
            and meta["code"] == digest(Path(mq91_decode.__file__)), "sealed predictions")
    rows = design(inputs)
    ans = load(decoded/"decisions.json")
    d = matrices(rows, ans)
    ids, part, group, dy, common = [np.array([r[k] for r in rows])
                                   for k in ("i", "part", "linked", "dy", "common")]
    pair = np.array([bool(r["xy"]) for r in rows])
    use = np.array([active(r) for r in rows])
    qlen = np.array([a["costs"].get("LQ") == a["costs"].get("LW") for a in ans])
    equal = np.array([a["costs"].get("EQ") == a["costs"].get("NQ") for a in ans])
    require((int(pair.sum()), int(use.sum()), int(common.sum())) == (435, 399, 394), "cohorts")
    reference = plan(base)
    q8 = align(donor, "q8", reference)
    np.testing.assert_array_equal(q8[1], ids)
    y = (labels(reference[1], ("hand",))+labels(reference[1], LOWER))[ids]
    require(np.isin(y, (-1, 1)).all(), "training labels")
    panel_masks = dict(all=np.ones(len(y), bool), pair=pair, main=use, EN_equal=pair & equal)
    masks = dict(up=dy < 0, down=dy > 0, equal_questions=qlen)
    for k in PARTS:
        panel_masks[k] = masks[k] = part == k
        masks["without_"+k] = part != k
    panels = {k: full(d, y, group, m) for k, m in panel_masks.items()}
    primary = main(d, y, group, use)
    subsets = {k: main(d, y, group, use & m) for k, m in masks.items()}
    joint = historical(prev, trust, ids, use, common, group, y, d["L"], q8[4])
    swap = {k: swap_stats(ans, y, pair, k) for k in ("D", "LQ", "EQ", "NQ")}
    gates = decision(panels, primary)
    out.mkdir()
    dump(out/"summary.json", dict(plan=PLAN, audit=CHECK, seed=SEED, decoded=pin,
                                 panels=panels, primary=primary, subsets=subsets,
                                 identical=joint, swaps=swap, gates=gates))
    dump(out/"sensitivity.json", sensitivity(d, y, pair, use))
    print((out/"summary.json").resolve())
    print("training 609 L-D", panels["all"]["L_D"])
    print("training 399", primary["L"]["correct"], primary["L"]["interaction"])
    print("equal donor", [(k, v["interaction"]["pp"]) for k, v in joint.items()])
    print(gates)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in "base inputs donor prev trust decoded pin out".split():
        ap.add_argument(field, type=str if field == "pin" else Path)
    run(*vars(ap.parse_args()).values())
