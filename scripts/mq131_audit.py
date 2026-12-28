"""Validate MQ131 votes, historical paths and replacement accounting before labels.

python -B scripts/mq131_audit.py MQ16 MQ69 MQ121 MQ130 RUN BLIND_SHA
Write check.json and a private audit lock. No training answers or extra inference.
"""
import argparse
import math
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq16_fit import direct
from mq25_data import MODELS, MQ16
from mq61_score import array
from mq77_inputs import seal, load
from mq77_policy import require, sign
from mq101_audit import PINS
from mq122_score import REF
from mq131_select import PANELS
import mq131_replay as replay

PREVIOUS = "a0d889c7653043a586361bdc377a78f3075953eb3eba1e7166386ca9113f711e"
same = np.testing.assert_array_equal


def word(scores):
    """Log of the pooled right/left ratio with a common normalization."""
    values = [float(v) for v in scores]
    scaled = [math.exp(v-max(values)) for v in values]
    return math.log(math.fsum(scaled[2:]))-math.log(math.fsum(scaled[:2]))


def main(source, body, history, last, root, pin):
    meta = seal(root/"blind", pin)
    require(meta["code"] == digest(Path(replay.__file__)), "version")
    seal(root/"selected", meta["selected"])
    seal(root/"tokens", meta["tokens"])
    d = array(root/"blind/pred.npz")
    for dataset in ("selected/roster.npz", "tokens/fees.npz"):
        for k, v in array(root/dataset).items():
            same(d[k], v)
    budget = load(root/"blind/budget.json")
    seal(body/"data", PINS["body"])
    same(array(body/"data/meta.npz")["ids"], d["ids"])
    seal(history/"blind", REF)
    ref = array(history/"blind/decisions.npz")
    same(d["ids"], ref["ids"])
    same(d["H"], ref["D_vote"][:, :2])
    ties = {}
    for j, (key, name) in enumerate(MODELS.items()):
        files = load(source/name/"seal.json", MQ16[name+"/seal.json"])["files"]
        path = source/name/"scores.npy"
        require(digest(path) == files["scores.npy"], "MQ16")
        z = np.load(path, allow_pickle=False)
        native = direct(z)
        scalar = [word(z[2, i, 2:]) for i in d["ids"]]
        np.testing.assert_allclose(scalar, native["word"][d["ids"]], rtol=0, atol=1e-12)
        same(sign(np.asarray(scalar)), d["W"][:, j])
        ties[key] = {}
        for a, f in dict(N="native", S="swap", E="ensemble", W="word").items():
            x = native[f][d["ids"]]
            same(d[a][:, j], sign(x))
            ties[key][a] = int(sum(d[a][:, j] != np.sign(x)))
        raw = array(body/"data"/(key+"_mirror.npz"))["direct"]
        for arm, x in (("HN", raw[:, 0]), ("HS", raw[:, 1]), ("H", raw.mean(1))):
            same(sign(x), d[arm][:, j])
    locks = seal(last/"blind", PREVIOUS)["files"]
    for k in ("R", "X", "C"):
        folder = last/"blind"/k
        seal(folder, locks[k+"/seal.json"])
        old = array(folder/"votes.npz")
        same(d["ids"], old["ids"])
        v, tokens, _ = replay.composite(d, d[k], "H")
        same(v, old["mean"][:, :2])
        same(tokens, old["bill"][:, :2])
    inputs = int(d["base_count"].sum())
    for panel in PANELS:
        use = d[panel]
        kept = d["base_tokens"][~use].sum(0)
        for a, slots in dict(N=[0], S=[1], E=[0, 1], W=[2], HN=[3], HS=[4], H=[3, 4]).items():
            row = budget[panel][a]
            add = sum(d["fees"][use, :, j].sum(0) for j in slots)
            same(row["tokens"], kept+add)
            same(row["inputs"], inputs-int(d["base_count"][use].sum())+len(slots)*int(use.sum()))
    result = dict(n=len(d["ids"]), low_votes=4*d["N"].size, high_votes=3*d["N"].size,
                  historical_sign_changes=ties, matched=["R", "X", "C"], budgets=len(PANELS)*7)
    dump(root/"blind/check.json", result)
    dump(root/"blind/audit.json", dict(code=digest(Path(__file__)), blind=pin,
         report=digest(root/"blind/check.json")))
    print(result, digest(root/"blind/audit.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=5, type=Path)
    cli.add_argument("pin")
    args = cli.parse_args()
    main(*args.paths, args.pin)
