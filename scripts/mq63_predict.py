"""Seal all MQ63 transport policies before scoring.

python -B scripts/mq63_predict.py BASE MQ8 MQ37_RUN MQ61 MQ62 ROOT Q4 Q8
Q4 and Q8 are completed capture folders. Writes private prediction arrays.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_score import sign
from mq50_loss import contrast
from mq61_data import KEYS
from mq61_score import array
from mq62_extract import projection
from mq62_score import check
from mq63_capture import replay, views
from mq63_views import build, PROTOCOL

PREVIOUS = "4ce1811efe6ce3001de746f7fc118fc4279807f330079c61c7f0d4b5b3e0b9d1"
POLICIES = ("F", "R", "L", "U", "T", "V", "C", "E")


def decode(z, odd):
    """Return scores for the rightmost candidate in original screen order."""
    require(z.shape in ((2, 10), (4, 10)) and np.isfinite(z).all(), "view block")
    m = np.logaddexp(z[:, 8], z[:, 9])-np.logaddexp(z[:, 6], z[:, 7])
    d0, d1 = m[:2]
    f = (d0-d1)/2
    if len(z) == 2:
        return dict.fromkeys(POLICIES, f)
    r0, r1 = m[2:]
    r, l, u = (r1-r0)/2, (d0-r0)/2, (r1-d1)/2
    return dict(F=f, R=r, L=l, U=u, T=u if odd else l, V=l if odd else u,
                C=-(d1+r0)/2 if odd else (d0+r1)/2, E=(f+r)/2)


def route(values, state, h, baseline):
    use = state == 3
    require(state.shape == h.shape == baseline.shape and np.array_equal(h != 0, use)
            and np.isin(h, [-1, 0, 1]).all() and np.isin(state, [-1, 0, 1, 2, 3]).all()
            and np.isin(baseline, [-1, 0, 1]).all() and values.shape == (sum(use),)
            and np.isfinite(values).all(), "routing")
    out = np.where(abs(state) == 1, state, baseline)
    out[use] = sign(values)*h[use]
    return out


def transport(rows, data, test, fallback):
    odd = np.array([int(t["sha"][-1], 16) % 2 for t in rows], bool)
    flip = np.array([t["reflect"] for t in rows], bool)
    require(all(len(z) == 2+2*int(use) for z, use in zip(data, flip, strict=True)), "scope")
    results = [decode(z, o) for z, o in zip(data, odd, strict=True)]
    action = {k: np.array([r[k] for r in results]) for k in POLICIES}
    np.testing.assert_allclose(action["L"]+action["U"], 2*action["E"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(contrast(np.stack([z[:2] for z in data]))[:, -1], action["F"])
    pred = {k: route(v, test["state"], test["h"], fallback) for k, v in action.items()}
    return pred, dict(**action, odd=odd, flip=flip)


def run(base, archive, prior, previous, direct, root, q4, q8):
    verify(direct/"predictions", {"seal.json": PREVIOUS})
    check(direct, previous)
    rows = build(base, archive, prior, previous/"input")
    blind = root/"views/jobs.json"
    require(rows == views(blind), "jobs")
    test = array(previous/"input/target.npz")
    out = root/"predictions"
    out.mkdir()
    captures, audit = {}, {}
    for key, path in zip(KEYS, (q4, q8), strict=True):
        data = replay(path, blind, archive, key)
        captures[key] = digest(path/"seal.json")
        w = np.load(path/"projection.npy", allow_pickle=False)
        np.testing.assert_array_equal(w, array(direct/"states"/(key+"_source.npz"))["projection"])
        states = np.load(path/"states.npy", allow_pickle=False)
        err = projection(states[:, None, :], w, np.concatenate(data)[:, None, :])
        b = array(direct/"predictions"/(key+"_high.npz"))
        pred, act = transport(rows, data, test, b["D"])
        scope = test["state"] == 3
        np.testing.assert_array_equal(pred["T"][~scope], b["B"][~scope])
        old = contrast(test[key][scope])[:, -1]
        prev = array(previous/"fit"/(key+"_target.npz"))["F"]
        np.testing.assert_array_equal(sign(old)*test["h"][scope], prev[scope])
        np.savez(out/(key+"_side.npz"), **pred)
        np.savez(out/(key+"_action.npz"), **act)
        timing = load(path/"seal.json")
        audit[key] = dict(max_error=err, changed=int(sum(sign(old) != sign(act["F"]))),
                          max_drift=float(abs(old-act["F"]).max()), peak_mib=timing["peak_mib"],
                          seconds=timing["seconds"], inputs=len(states))
        print(key, audit[key])
    dump(out/"audit.json", audit)
    dump(out/"seal.json", dict(captures=captures, jobs=digest(blind), previous=PREVIOUS,
         code=digest(Path(__file__)), protocol=digest(PROTOCOL),
         files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "prior", "previous", "direct", "root", "q4", "q8"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
