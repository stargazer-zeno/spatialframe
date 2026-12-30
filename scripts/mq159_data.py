"""Read and align the pinned MirrorQA training records for MQ159.

The shared MQ16 verifier loads original training labels, never new targets.
Keep those labels outside all feature construction and row selection.
"""
from pathlib import Path

import numpy as np

from mq8_data import digest
from mq16_fit import require, load
from mq158_fit import source, MODELS
from mq158_replay import sealed
from mq158_score import components, PINS

COLOR = "af319db0bb3b7c16bf870a5e9a97bde1429a97ac0eb8c60bc7b2113877090b67"
HEADS = ("multi2", "native", "mirror", "split2", "axis_X", "P", "body")


def signature():
    root = Path(__file__).resolve().parent
    files = [root/f"mq159_{x}.py" for x in ("data", "fit", "gate")]
    files += [root.parent/"reports/mq159_nested/protocol.md"]
    return {k.name: digest(k) for k in files}


def validate_colors(screen, order, route_order, old):
    require(screen.shape == (len(old), 2) and np.isfinite(screen).all(), "missing observations")
    require(order.shape == old.shape and np.all(np.abs(order) == 1)
            and np.array_equal(order, route_order), "body order")
    x = screen*order[:, None]
    mean = x.mean(1)
    require(np.all(abs(mean) > 1e-12) and np.array_equal(np.sign(mean), old), "Full sign")
    return x


def inputs(root, full, colors, prior, pin):
    upstream = sealed(prior, pin)
    for name, h in PINS.items():
        require(digest(full/name) == h, "Full revision")
    require(digest(colors/"seal.json") == COLOR, "MQ69 revision")
    hashes = load(colors/"seal.json")["files"]
    for name in ("meta.npz", "q4_mirror.npz", "q8_mirror.npz"):
        require(digest(colors/name) == hashes[name], "MQ69 "+name)
    rows, tags, y, folds, archives, _ = source(root)
    comp = components(rows, tags, folds)
    require(len(set(comp)) == 601, "training groups")
    with np.load(full/"mirror.npz") as z, np.load(colors/"meta.npz") as a:
        ids, part, groups = z["ids"], z["part"], z["group"]
        require(len(set(ids)) == len(ids) == 609 and min(ids) >= 0 and max(ids) < len(y), "cohort")
        require(len(set(comp[ids])) == len(set(groups)) == len(set(zip(groups, comp[ids]))) == 484,
                "group mismatch")
        np.testing.assert_array_equal(z["sha"], [rows[i]["sha"] for i in ids])
        np.testing.assert_array_equal(part, [tags[i]["part"] for i in ids])
        ix = np.argsort(a["ids"])
        for name in ("ids", "part", "group"):
            np.testing.assert_array_equal(a[name][ix], z[name])
        routes = load(full/"routes.json")
        active = np.array([r["kind"] == "original" for r in routes])
        require(active.shape == (609,) and active.sum() == 223, "original candidates")
        order = np.array([r["order"] for r in routes])[active]
        base = z["Full"][:, :2].copy()
        np.testing.assert_array_equal(base[active], z["X"][active, :2])
        require(np.all(z["cost_Full"][active, 0] == 2) and z["cost_Full"][:, 0].sum() == 574,
                "baseline cost")
    pairs, outer = {}, {}
    for j, m in enumerate(MODELS):
        with np.load(colors/(m+"_mirror.npz")) as z:
            pairs[m] = validate_colors(z["screen"][ix][active], z["h"][ix][active],
                                       order, base[active, j])
        with np.load(prior/(m+".npz")) as z:
            outer[m] = np.column_stack([z[k][ids[active]] for k in HEADS])
        require(np.isfinite(outer[m]).all(), "nonfinite outer margins")
    panel = dict(ids=ids, active=active, groups=groups, part=part, base=base)
    return y, folds, archives, panel, pairs, outer, upstream["inputs"]
