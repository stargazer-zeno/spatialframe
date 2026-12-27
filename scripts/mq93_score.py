"""Report paired MQ93 effects and the decision fixed before training.

python -B scripts/mq93_score.py BASE PREPARED FIT FIT_PIN NEW
The FIT and PREPARED archives contain only the original training panel.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import require
from mq30_data import plan
from mq61_score import array
from mq77_inputs import seal
from mq91_stats import compare
from mq93_fit import design, protocol, train_y
from mq93_prepare import PARTS, MODELS
from mq93_kernel import OUTPUTS, SEED

ARMS = ("R", "M")+OUTPUTS


def masks(b):
    p, d = b["h"] != 0, b["delta"]
    return dict(all=np.ones(len(p), bool), pair=p, opposed=(d > 0).any(1) & (d < 0).any(1),
                frequent=b["hot"], rest=~b["hot"], fallback=~p, manual=b["rule"] != 0,
                uncovered=p & (b["rule"] == 0), **{k: b["part"] == k for k in PARTS},
                **{"fold_"+str(j): b["fold"] == j for j in range(4)})


def oracle(d, h, baseline, y, use):
    """Only answers supported by the seven fixed positive-direction measurements."""
    answer = np.sign(d)*h[:, None]
    unsupported = ~answer.any(1)
    different = (answer == -baseline[:, None]).any(1)
    possible = (answer == y[:, None]).any(1)
    missed = use & (baseline != y)
    gain = missed & possible
    return dict(n=int(use.sum()), missed=int(missed.sum()), alternatives=int((use & different).sum()),
                no_measurement=int((missed & unsupported).sum()),
                only_same=int((missed & ~unsupported & ~possible).sum()),
                recoverable=int(gain.sum()), max_correct=int(use.sum()-missed.sum()+gain.sum()))


def gates(rows):
    against = {}
    for key in ("M", "S"):
        against[key] = dict(above=rows["all"][key]["lower_positive"],
                            rest=rows["rest"][key]["net"] > 0,
                            limbs=all(rows[k][key]["net"] >= 0 for k in PARTS))
    return dict(against=against, keep=all(all(x.values()) for x in against.values()))


def evaluate(b, d, y):
    group, h = b["group"], b["h"]
    mask = masks(b)
    ref = d["I"]
    require(set(d) == set(ARMS) and np.isin(d["M"], (-1, 1)).all(), "arm coverage")
    for x in d.values():
        require(x.shape == y.shape and np.isin(x, (-1, 0, 1)).all()
                and np.array_equal(x[h == 0], d["R"][h == 0]), "fallback changed")
    panels, diffs = {}, {}
    for k, use in mask.items():
        panels[k] = dict(n=int(use.sum()), groups=len(set(group[use])),
                         correct={a: int((d[a][use] == y[use]).sum()) for a in ARMS},
                         ties={a: int((d[a][use] == 0).sum()) for a in ARMS})
        keys = [a for a in ARMS if a != "I"] if k == "all" else ["M", "S", "R", "T"]
        diffs[k] = {a: dict(**compare(ref[use], d[a][use], y[use], group[use]),
                              flips=int((ref[use] != d[a][use]).sum())) for a in keys}
    ceilings = {k: oracle(b["delta"], h, d["M"], y, mask[k])
                for k in ("all", "pair", "rest", "frequent", *PARTS)}
    lexical = {k: compare(d["V"], d[k], y, group) for k in ("I", "M", "R")}
    return dict(panels=panels, I_minus=diffs, V_minus=lexical, oracle=ceilings, gates=gates(diffs))


def run(base, source, fit, pin, out):
    meta = seal(fit, pin)
    require(meta["version"] == protocol(), "fit version")
    b = design(source)
    y = train_y(plan(base)[1], b["ids"])
    result = {}
    for key in MODELS:
        pred = array(fit/(key+".npz"))
        result[key] = evaluate(b, pred, y)
        a = result[key]["panels"]["all"]["correct"]
        require((a["R"], a["M"]) == {"q4": (439, 449), "q8": (433, 454)}[key], "MQ72 replay")
        print(key, "MirrorQA 609 train", a)
        for k in ("M", "S"):
            print("I minus", k, "(pp)", result[key]["I_minus"]["all"][k])
        print(key, result[key]["gates"])
    out.mkdir()
    dump(out/"summary.json", dict(models=result, design=meta["version"], fitted=pin,
                                  seed=SEED, keep=all(x["gates"]["keep"] for x in result.values())))
    print((out/"summary.json").resolve(), digest(out/"summary.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in "base source fit pin out".split():
        ap.add_argument(key, type=str if key == "pin" else Path)
    run(**vars(ap.parse_args()))
