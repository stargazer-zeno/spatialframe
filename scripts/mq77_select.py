"""Lock MQ77 third-query choices without decoding transfer outcomes.

python -B scripts/mq77_select.py PAIRED_INPUTS NEW_DIR
The policy sees two first margins. Source labels are only used for source auditing and fitting.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import MODELS, PROTOCOL, TRAIN, load
import mq77_inputs
import mq77_policy as policy
from mq77_policy import bound, controls, require, sufficient, transfer


def read_bank(path, meta):
    require(digest(path) == meta["files"][path.name], "input version")
    with np.load(path, allow_pickle=False) as obj:
        return dict(obj)


def select(data, out):
    meta = load(data / "seal.json")
    require(meta["source"] == TRAIN and meta["protocol"] == digest(PROTOCOL) and
            meta["code"] == digest(Path(mq77_inputs.__file__)), "input protocol")
    source, first, check = {}, {}, {}
    out.mkdir()
    for key in MODELS:
        source[key] = d = read_bank(data / (key + "_0_out.npz"), meta)
        for block in (0, 1):
            first[key, block] = read_bank(data / f"{key}_{block}_first.npz", meta)
        check[key] = bound(first[key, 0]["hash"], d["answers"], d["y"], d["noun"])
    gate = all(sufficient(record) for record in check.values())
    print("Source screening", check, "estimate tables", gate)
    rules = {}
    for key, other in (MODELS, MODELS[::-1]):
        d = source[key]
        for schedule, old in first[key, 0].items():
            new = first[key, 1][schedule]
            a, b = controls(old), controls(new)
            if gate:
                a["own"], b["own"], rules[key + schedule] = transfer(
                    old, d["answers"], d["y"], d["noun"], new)
                z = source[other]
                _, b["cross"], _ = transfer(first[other, 0][schedule], z["answers"],
                                             z["y"], z["noun"], new)
            for block, routes in enumerate((a, b)):
                np.savez(out / f"{key}_{block}_{schedule}.npz", **routes)
    dump(out / "routes.json", dict(trained=gate, source=check, tables=rules))
    dump(out / "seal.json", dict(data=digest(data / "seal.json"),
         code=digest(Path(__file__)), policy=digest(Path(policy.__file__)),
         files={p.name: digest(p) for p in out.iterdir()}))
    print(digest(out / "seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    select(**vars(parser.parse_args()))
