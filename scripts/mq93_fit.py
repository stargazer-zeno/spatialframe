"""Fit fixed-budget geometry comparisons on MirrorQA training answers.

python -B scripts/mq93_fit.py BASE PREPARED NEW
BASE is MQ16. Private output includes dual coefficients, held-out margins,
and a reproducible control permutation. No development or test answers.
"""
import argparse
from pathlib import Path
import time
import numpy as np

from mq8_data import digest, dump
from mq16_features import MODES
from mq16_fit import check_archive, require, load
from mq25_data import MODELS
from mq25_score import sign
from mq30_data import plan, labels, LOWER
from mq61_score import array
from mq77_inputs import seal
import mq93_prepare
import mq93_kernel
from mq93_prepare import ROOT, PLAN, PREV
from mq93_kernel import lexical, shuffle, geometry, crossfit

TRAIN = "236e2b1d173a91c705a1dbec7011018c65eaed3c9d6f78905d28e5d993b8df1b"
INPUT = "af837c2a201fdd895a6abb448915dbae4bc66c2474b69e210bdd6985e55a049d"


def protocol():
    require(digest(ROOT/"training.md") == TRAIN and digest(ROOT/"protocol.md") == PLAN,
            "analysis revision")
    return dict(plan=PLAN, training=TRAIN, input=INPUT, fit=digest(Path(__file__)),
                kernel=digest(Path(mq93_kernel.__file__)))


def design(folder):
    meta = seal(folder, INPUT)
    require(meta["code"] == digest(Path(mq93_prepare.__file__)) and meta["plan"] == PLAN and
            meta["prior"] == PREV and load(folder/"coverage.json")["allowed"], "coverage")
    return array(folder/"bank.npz")


def canonical(public, ids):
    """Use one public historical text state per identical canonical prompt."""
    first = {}
    take = []
    for i in ids:
        r = public[i]
        ok = r["options"] == ["A. Left", "B. Right"]
        take.append(first.setdefault(r["question"], i) if ok else -1)
    return np.asarray(take)


def cache(base, name, take):
    state, _, cfg, _, costs = check_archive(base/name, name, digest(base/"plan/public.jsonl"))
    ok = take >= 0
    tmp = np.zeros((len(take), state.shape[-1]), dtype=float)
    tmp[ok] = state[MODES.index("text"), take[ok], -1]
    stats = dict(extra_text_rows=int(ok.sum()), unique_prompts=len(set(take[ok])),
                 template_fallback=int((~ok).sum()), source_1072_tokens=costs["text"]["tokens"],
                 model=name, revision=cfg["revision"], depth=cfg["depths"][-1])
    return tmp, stats


def train_y(idx, ids):
    y = (labels(idx, ("hand",))+labels(idx, LOWER))[ids]
    require(np.isin(y, (-1, 1)).all(), "answers")
    return y


def run(base, source, out):
    meta = protocol()
    bank = design(source)
    public, index, folds, parts = plan(base)
    ids = bank["ids"]
    pair = np.flatnonzero(bank["h"])
    for a, b in ((bank["fold"], folds[ids]), (bank["part"], parts[ids]),
                 (bank["text"], [public[i]["question"] for i in ids])):
        np.testing.assert_array_equal(a, b)
    h, fold, part, group = [bank[k][pair] for k in ("h", "fold", "part", "group")]
    take = canonical(public, ids[pair])
    valid = take >= 0
    require(valid.sum() == 434 and len(pair) == 435, "text eligibility")
    order = shuffle(fold, part, bank["norm"][pair], group)
    x = lexical(bank["text"][pair])
    z = geometry(bank["delta"][pair], h)
    np.testing.assert_allclose(geometry(-bank["delta"][pair], -h), z)
    vectors = {k: cache(base, name, take) for k, name in MODELS.items()}
    out.mkdir()
    y = train_y(index, ids[pair])
    log = {}
    for key, (q, stats) in vectors.items():
        m = h*np.tanh(bank[key+"_m"][pair]/3.)
        before = time.perf_counter()
        score, values = crossfit(x, z, m, h, fold, order, valid, q, y)
        elapsed = time.perf_counter()-before
        raw = bank[key+"_R"]
        pred = dict(R=raw, M=bank[key+"_M"])
        for k, v in score.items():
            a = raw.copy()
            a[pair] = sign(v)
            pred[k] = a
        np.savez(out/(key+".npz"), **pred)
        np.savez(out/(key+"_fit.npz"), **values, **score, order=order, take=take, paired=pair)
        log[key] = dict(**stats, fit_seconds=round(elapsed, 5), fits=len(values), visual_inputs=1026,
                        swap_by_fold=np.bincount(bank["fold"][bank[key+"_more"]]).tolist())
        print(key, log[key])
    require(meta == protocol(), "changed while fitting")
    dump(out/"cost.json", log)
    dump(out/"seal.json", dict(version=meta, files={f.name: digest(f) for f in out.iterdir()}))
    print(out.resolve(), digest(out/"seal.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in "base source out".split():
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
