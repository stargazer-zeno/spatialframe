"""Blind original-image replay and routing, with no MirrorQA labels or colored inputs.

python -B scripts/mq62_predict.py BASE MQ8 MQ37_RUN MQ61_INPUT ROOT Q4 Q8
ROOT contains views, states and fit. Writes ROOT/predictions.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump, digest
from mq16_fit import require, load
from mq23_transfer import verify
from mq61_data import KEYS, sealed
from mq61_score import array
from mq62_views import build, PROTOCOL, SOURCE
from mq62_capture import replay, views
from mq62_extract import state, direct
import mq62_fit
from mq62_fit import apply


def predict(pair, logits, heads, h, status):
    require(pair.ndim == 3 and pair.shape[:2] == (len(h), 2) and
            np.isfinite(pair).all() and np.isin(status, [-1, 0, 1, 2, 3]).all() and
            np.array_equal(status == 3, h != 0), "routing")
    both = status == 3
    d = direct(logits)
    base = np.where(abs(status) == 1, status, d)
    out = dict(D=d, B=base)
    scores = apply(heads, pair[both].astype(float).mean(axis=1), h[both])
    for k, values in scores.items():
        v = base.copy()
        v[both] = values
        out[k] = v
    return out


def run(base, archive, prior, folder, root, q4, q8):
    sealed(folder, SOURCE)
    fit, states = root/"fit", root/"states"
    meta = load(fit/"seal.json")
    require(meta["code"] == digest(Path(mq62_fit.__file__)) and
            meta["states"] == digest(states/"seal.json") and
            meta["protocol"] == digest(PROTOCOL), "fit binding")
    verify(fit, meta["files"])
    verify(states, load(states/"seal.json")["files"])
    path = root/"views/jobs.json"
    require(views(path) == build(base, archive, prior, folder), "request binding")
    test = array(folder/"target.npz")
    out = root/"predictions"
    out.mkdir()
    audit, sources = {}, {}
    for key, f in zip(KEYS, (q4, q8), strict=True):
        high = replay(f, path, archive, key)
        sources[key] = digest(f/"seal.json")
        with np.load(states/(key+"_source.npz"), allow_pickle=False) as src:
            w = src["projection"]
        h, err = state(f, high, w)
        old = array(states/(key+"_low.npz"))
        require(h.shape == old["clean"].shape, "resolutions")
        heads = array(fit/(key+"_params.npz"))
        for name, x, z in (("high", h, high), ("low", old["clean"], old["logits"])):
            pred = predict(x, z, heads, test["h"], test["state"])
            np.savez(out/(key+"_"+name+".npz"), **pred)
        previous = test[key+"_choice"]
        audit[key] = dict(max_error=err, vs_mq48=int(sum(direct(high) != direct(previous))),
             score_changes=int(np.any(high != previous, axis=2).sum()),
             max_score_drift=float(abs(high-previous).max()),
             vs_mq16=int(sum(direct(high) != direct(old["logits"]))))
        print(key, audit[key], flush=True)
    dump(out/"audit.json", audit)
    dump(out/"seal.json", dict(fit=digest(fit/"seal.json"), code=digest(Path(__file__)),
         captures=sources, files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "prior", "folder", "root", "q4", "q8"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
