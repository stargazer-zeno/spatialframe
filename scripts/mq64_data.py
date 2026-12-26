"""Prepare paired HICO data and split MirrorQA first requests from withheld scores.

python -B scripts/mq64_data.py MQ61 MQ62 MQ63 Q4_CAPTURE Q8_CAPTURE ROOT
No training answers are decoded. Only original ring inputs are retained.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, read
from mq16_fit import require, load
from mq23_transfer import verify
from mq61_data import KEYS
from mq62_extract import projection
from mq62_views import SOURCE
from mq63_capture import views
from mq63_predict import PREVIOUS

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq64_budget/protocol.md"
STATES = "04c46eefc6e6bed069dc2c3ca853fb8c299829a6b6524e26b522e81ee5c69a87"
DECISIONS = "a90f183a36855d3a285d135c629343691b2278548d1fe48e6b9caf198ae2411e"
MODES = ("hash", "red", "blue")


def archive(p, pin):
    verify(p, {"seal.json": pin})
    s = load(p/"seal.json")
    verify(p, s["files"])
    return s


def seal(out, code, **values):
    dump(out/"seal.json", dict(files={p.name: digest(p) for p in out.iterdir()},
         code=digest(Path(code)), protocol=digest(PROTOCOL), **values))


def check(p, module):
    s = load(p/"seal.json")
    require(s["protocol"] == digest(PROTOCOL) and s["code"] == digest(Path(module.__file__)), "code")
    verify(p, s["files"])
    return s


def color(z):
    require(z.ndim == 3 and z.shape[1:] == (2, 10) and np.isfinite(z).all(), "scores")
    return np.logaddexp(z[:, :, 8], z[:, :, 9])-np.logaddexp(z[:, :, 6], z[:, :, 7])


def first(sha, x, d, j):
    n = len(sha)
    require(j.shape == (n,) and np.isin(j, [0, 1]).all() and
            x.shape[:2] == d.shape == (n, 2), "selection")
    return dict(sha=sha, x=x[np.arange(n), j], d=d[np.arange(n), j], j=j)


def original(rows, jobs, states):
    selected, z, offset = [], [], 0
    for i, (job, row) in enumerate(zip(jobs, rows, strict=True)):
        n = 2+2*int(job["reflect"])
        require(row["i"] == i and len(row["scores"]) == n, "variable block")
        selected.append(states[offset:offset+2])
        z.append(row["scores"][:2])
        offset += n
    require(offset == len(states), "state tail")
    return np.stack(selected), np.array(z, float)


def run(prior, direct, capture, q4, q8, root):
    archive(prior/"input", SOURCE)
    archive(direct/"states", STATES)
    archive(direct/"predictions", PREVIOUS)
    record = archive(capture/"predictions", DECISIONS)
    jobs = views(capture/"views/jobs.json")
    sha = np.array([r["sha"] for r in jobs])
    mode = np.array([int(s[-1], 16) % 2 for s in sha])
    require(len(set(sha)) == 184, "photo identity")
    out = root/"data"
    out.mkdir()
    audit = {}
    with np.load(prior/"input/train.npz", allow_pickle=False) as train:
        block = train["block"]
        nouns = [set(train["noun"][block == i]) for i in (0, 1)]
        require([len(g) for g in nouns] == [28, 22] and not nouns[0] & nouns[1]
                and np.bincount(block).tolist() == [84, 114] and len(set(train["sha"])) == 198
                and not set(train["sha"]) & set(sha), "source isolation")
        for k, path in zip(KEYS, (q4, q8), strict=True):
            archive(path, record["captures"][k])
            require(load(path/"config.json")["source"] == record["jobs"], "capture version")
            with np.load(direct/"states"/(k+"_source.npz"), allow_pickle=False) as f:
                train_x, w = f["tag"], f["projection"]
            src_err = projection(train_x, w, train[k])
            np.testing.assert_array_equal(w, np.load(path/"projection.npy", allow_pickle=False))
            x, z = original(read(path/"scores.jsonl"), jobs, np.load(path/"states.npy", allow_pickle=False))
            target_err = projection(x, w, z)
            d = color(z)
            with np.load(capture/"predictions"/(k+"_action.npz"), allow_pickle=False) as a:
                np.testing.assert_allclose((d[:, 0]-d[:, 1])/2, a["F"], rtol=0, atol=1e-12)
            np.savez(out/(k+"_source.npz"), x=train_x, d=color(train[k]), block=block)
            np.savez(out/(k+"_held.npz"), d=d, sha=sha)
            for name, j in zip(MODES, (mode, mode*0, mode*0+1), strict=True):
                np.savez(out/(k+"_"+name+".npz"), **first(sha, x, d, j))
            audit[k] = dict(train=src_err, target=target_err, width=x.shape[2], left_blue=int(sum(mode)))
            print(k, audit[k])
    seal(out, __file__, source=SOURCE, captures=DECISIONS, states=STATES, errors=audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("prior", "direct", "capture", "q4", "q8", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
