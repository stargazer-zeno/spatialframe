"""Fit and freeze MQ162 on a single CPU thread using existing training states.

python -B scripts/mq162_fit.py TRAIN16 FIT158 ROSTER PIN NEW_DIR
Only original training labels are used. No image or backbone is loaded.
"""
import argparse
from pathlib import Path
import sys
import time
import numpy as np

from mq8_data import DATA, checked, digest, dump
from mq30_data import decode
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq158_replay import sealed
from mq160_kernel import archive
from mq161_evidence import FIT, PRIOR, MODELS, same
from mq162_roster import panel
from mq162_kernel import EPS, KEYS, freedom, kernels, solve


def signature():
    here = Path(__file__).resolve().parent
    return {p.name: digest(p) for p in (here/"mq162_kernel.py", here/"mq162_roster.py", Path(__file__))}


def training(root, split):
    meta = load(root/"fit/seal.json", FIT)
    require(digest(root/"plan/seal.json") == meta["inputs"] and
            digest(DATA/"train_gold.jsonl") == meta["assets"]["train_gold.jsonl"], "training source")
    index = checked(root/"plan", "index.jsonl", "seal.json")
    same([t["fold"] for t in index], split)
    for fold in range(4):
        train = split != fold
        ids = [x["id"] for x, t in zip(index, train, strict=True) if t]
        require(len(set(ids)) == len(ids) == 804 and (~train).sum() == 268, "fold")
        with (DATA/"train_gold.jsonl").open("rb") as stream:
            gold = decode(stream, set(ids))
        yield fold, train, np.array([gold[j] for j in ids], dtype=float)


def ref_margins(source, old, model):
    p = source/"fit"/(MODELS[model]+".margins.npz")
    require(digest(p) == load(source/"fit/seal.json", FIT)["files"][p.name], "original margins")
    original = array(p)
    previous = array(old/(model+".npz"))
    return dict(T=[original["late_text"]], I=[original["late"], previous["native"]],
                IHRV=[previous["multi"]], IHRV2=[previous["multi2"]])


def check(scores, prior):
    out = {}
    for k, arrays in prior.items():
        errors = []
        for original in arrays:
            err = float(abs(scores[k]-original).max())
            require(err < EPS and np.isfinite(err), "reference drift "+k)
            same(np.sign(scores[k]), np.sign(original))
            same(sign(scores[k]), sign(original))
            errors.append(err)
        out[k] = errors
    return out


def products(source, m):
    raw, txt = archive(source, m)
    grams, times = {}, {}
    for k, h in zip("IHRVT", [*raw, txt], strict=True):
        start = time.process_time()
        a = np.asarray(h, dtype=np.float64)
        grams[k] = a@a.T
        times[k] = time.process_time()-start
    return grams, times


def assemble(a, ids, direct, margins):
    require(len(a) == len(ids) == len(direct) and np.all(abs(a) == 1), "base")
    pred = sign(margins[ids])
    return np.where(direct & (pred != 0), pred, a)


def fit(source, old, roster, pin, out):
    start = time.monotonic()
    code = signature()
    d = panel(roster, pin)
    prior = sealed(old, PRIOR)
    out.mkdir()
    info = dict(roster=pin, fit=PRIOR, code=code, inputs=prior["inputs"], precision="float64",
                numpy=np.__version__, python=sys.version.split()[0], models={})
    mask = d["branch"][d["ids"]] == "direct"
    for j, m in enumerate(MODELS):
        ref = ref_margins(source, old, m)
        grams, gt = products(source, m)
        score = {k: np.full(len(d["folds"]), np.nan) for k in KEYS}
        times = {k: [] for k in KEYS}
        df = {k: [] for k in KEYS}
        residual = 0.
        core = 0.
        for fold, train, labels in training(source, d["folds"]):
            begin = time.process_time()
            ks = kernels(grams, train)
            core += time.process_time()-begin
            weights = {}
            for k in ("IHRV", "IHRV2", "I", "T", "I2", "T2", "IH", "IH2", "separate"):
                begin = time.process_time()
                score[k][~train], weights[k], error = solve(ks[k], train, labels)
                times[k].append(time.process_time()-begin)
                residual = max(error, residual)
                df[k].append(freedom(ks[k][train]))
                if k in ref:
                    check({k: score[k][~train]}, {k: [a[~train] for a in ref[k]]})
            np.savez(out/f"{m}.{fold}.npz", **weights)
            print(m, fold, int(train.sum()), "ok", round(time.monotonic()-start, 2), flush=True)
        err = check(score, ref)
        answers = {k: assemble(d["base"][:, j], d["ids"], mask, v) for k, v in score.items()}
        np.savez(out/(m+".npz"), **score)
        np.savez(out/(m+".actions.npz"), **answers)
        info["models"][m] = dict(reference=err, residual=residual, product_cpu=gt,
                                  prepare_cpu=core, solve_cpu=times, degrees=df)
        print(m, "references", err, "max residual", residual, flush=True)
    require(signature() == code, "source changed")
    info.update(elapsed=time.monotonic()-start)
    dump(out/"fit.json", info)
    dump(out/"seal.json", dict(code=code, roster=pin, files={p.name: digest(p) for p in out.iterdir()}))
    print("sealed", digest(out/"seal.json"))


def frozen(folder, key, pin):
    meta = seal(folder, key)
    require(meta["code"] == signature() and meta["roster"] == pin, "fit version")
    files = {m+s+".npz" for m in MODELS for s in ("", ".0", ".1", ".2", ".3", ".actions")}
    require(set(meta["files"]) == files | {"fit.json"}, "fit completeness")
    return load(folder/"fit.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "old", "roster", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    fit(**vars(cli.parse_args()))
