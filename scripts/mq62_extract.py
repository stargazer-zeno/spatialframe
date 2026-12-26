"""Recover unmarked, color-swapped and low-resolution states for MQ62.

python -B scripts/mq62_extract.py BASE ARCHIVE MQ61_INPUT MQ57 MQ58 MQ60
    MQ57_Q4 MQ57_Q8 MQ58_Q4 MQ58_Q8 MQ60_Q4 MQ60_Q8 NEW
Q arguments are sealed output folders. No target answers are used.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import dump, digest
from mq16_fit import check_archive, load, require
from mq23_transfer import verify
from mq25_data import MQ16, MODELS
from mq25_score import sign
from mq57_capture import replay as replay57
from mq58_capture import replay as replay58
from mq58_score import OLD
from mq59_score import PRIOR
from mq60_capture import replay as replay60
from mq61_data import sealed, SCORE, KEYS
from mq61_score import array
from mq62_views import SOURCE, PROTOCOL


def direct(z):
    require(z.ndim == 3 and z.shape[1] == 2 and np.isfinite(z).all(), "option logits")
    return sign(((z[:, 0, 1]-z[:, 0, 0])-(z[:, 1, 1]-z[:, 1, 0]))/2)


def projection(h, w, z):
    require(h.ndim == 3 and w.shape[1] == h.shape[2] and
            z.shape == h.shape[:2]+(len(w),) and np.isfinite(h).all(), "projection size")
    err = float(np.max(abs(h.astype(float) @ w.astype(float).T-z)))
    require(err < 1e-3, "projection discrepancy")
    return err


def state(folder, z, w):
    np.testing.assert_array_equal(np.load(folder/"projection.npy", allow_pickle=False), w)
    a = np.load(folder/"states.npy", allow_pickle=False)
    require(a.dtype == np.float32, "source states")
    return a, projection(a, w, z)


def low(base, key, w, test):
    h, z, cfg, _, _ = check_archive(base/MODELS[key], MODELS[key], digest(base/"plan/public.jsonl"))
    ids = test["ids"]
    require(cfg["modes"][:2] == ["native", "swap"] and cfg["pixels"] == [65536, 196608], "legacy")
    h = h[:2, ids, -1].transpose(1, 0, 2).astype(float)
    z = z[:2, ids].transpose(1, 0, 2).astype(float)
    err = projection(h, w[:6], z)
    np.testing.assert_array_equal(direct(z), direct(h @ w[:6].T))
    return h, z, err, [a[0] for a in cfg["ids"]]


def assemble(train, key, jobs, activations, scores):
    x, tag, opt = [], [], []
    first, second, last = activations
    s, t, u = scores
    orig, actions, combined = jobs
    for i, (b, r, j) in enumerate(zip(train["block"], train["row"], train["job"], strict=True)):
        if b == 0:
            a, v = orig[r], actions[j]
            clean, colored, logits, teacher = first[r, :2], second[j], s[r, :2], t[j]
        else:
            a, v = combined[j-1], combined[j]
            require(j > 0 and not a["points"] and a["i"] == r, "paired views")
            clean, colored, logits, teacher = last[j-1], last[j], u[j-1], u[j]
        require(v["i"] == r and v["points"] and a["sha"] == v["sha"] == train["sha"][i]
                and a["name"] == v["name"] == train["noun"][i] and a["person"] == v["person"],
                "same actor and photo")
        np.testing.assert_array_equal(teacher, train[key][i])
        x.append(clean)
        tag.append(colored)
        opt.append(logits)
    return np.stack(x), np.stack(tag), np.stack(opt)


def run(base, archive, folder, old, mid, new, a4, a8, b4, b8, c4, c8, out):
    verify(base, MQ16)
    sealed(folder, SOURCE)
    train, test = [array(folder/(k+".npz")) for k in ("train", "target")]
    require(len(train["y"]) == 198 and len(set(train["sha"])) == 198 and
            len(set(train["noun"])) == 50 and len(test["ids"]) == 240, "panel")
    pins = [sealed(old/"score", OLD)["source"], sealed(mid/"score", PRIOR)["source"],
            sealed(new/"score", SCORE)["captures"]]
    paths = [old/"blind", mid/"geometry/jobs.json", new/"pose/jobs.json"]
    jobs = [load(paths[0]/"views.json"), load(paths[1]), load(paths[2])]
    out.mkdir()
    audit = {}
    for k, trio in zip(KEYS, ((a4, b4, c4), (a8, b8, c8)), strict=True):
        w = np.load(trio[0]/"projection.npy", allow_pickle=False)
        activations, scores, errors = [], [], []
        for f, p, pin, replay in zip(trio, paths, pins, (replay57, replay58, replay60), strict=True):
            require(digest(f/"seal.json") == pin[k], "sealed role")
            z = replay(f, p, archive, k)
            h, err = state(f, z, w)
            scores.append(z)
            activations.append(h)
            errors.append(err)
        clean, tag, logits = assemble(train, k, jobs, activations, scores)
        legacy, old_z, low_error, ids = low(base, k, w, test)
        require(ids == load(trio[0]/"config.json")["ids"][:6], "legacy token order")
        np.savez(out/(k+"_source.npz"), clean=clean, tag=tag, logits=logits, projection=w)
        np.savez(out/(k+"_low.npz"), clean=legacy, logits=old_z)
        audit[k] = dict(projection=errors, legacy=low_error, n=len(clean), width=w.shape[-1],
                        legacy_drift=int(sum(direct(old_z) != direct(test[k+"_choice"]))))
        print(k, audit[k], flush=True)
    dump(out/"audit.json", audit)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(PROTOCOL),
                               files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "folder", "old", "mid", "new", "a4", "a8", "b4", "b8", "c4", "c8", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
