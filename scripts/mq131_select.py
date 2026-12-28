"""Freeze MQ131 training panels, image identity and readout versions before scoring.

python -B scripts/mq131_select.py MQ16 HAND43 LOWER43 MQ129 MQ130 NEW
Produce a private roster and an aggregate coverage and configuration report.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
import mq16_features as small
from mq25_data import MODELS, MQ16
from mq30_data import plan
from mq49_cross import PINS
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq130_select import SELECTED, PARTS

MASKS = "b45d16e1d85e6d6bdf55d4a96da13624b6895a91ca484b335509b07ab21ed21a"
DESIGN = Path(__file__).resolve().parents[1]/"reports/mq131_word/protocol.md"
PANELS = ("D", "R", "X", "C", "All")
same = np.testing.assert_array_equal


def profiles(source, hand, lower):
    configs = {}
    for key, name in MODELS.items():
        folder = source/name
        files = load(folder/"seal.json", MQ16[name+"/seal.json"])["files"]
        s = load(folder/"config.json", files["config.json"])
        require(s["code"] == digest(Path(small.__file__)) and s["jobs"] == digest(source/"plan/public.jsonl")
                and s["model"] == name and s["batch"] == 8 and s["pixels"] == small.PIXELS
                and tuple(s["labels"]) == small.TOKENS and tuple(s["modes"]) == small.MODES, "MQ16")
        keys = ("model", "revision", "transformers", "torch", "attention", "dtype")
        ids = [i for i, in s["ids"]]
        cfg = dict(**{k: s[k] for k in keys}, ids=ids, low=s["pixels"], low_batch=s["batch"],
                   low_seed=s["seed"])
        for part, root in (("hand", hand), ("lower", lower)):
            pin = load(root/"blind/seal.json", PINS[part])["inputs"][key]["seal"]
            files = load(root/key/"seal.json", pin)["files"]
            b = load(root/key/"config.json", files["config.json"])["binding"]
            b = b.get("base", b)
            require(all(b[k] == s[k] for k in keys) and b["ids"][:6] == ids and
                    b["pixels"] == [65536, 524288] and b["batch"] == 4 and
                    b["seed"] == 20261225 and not b["thinking"], "historical direct")
            cfg.update(high=b["pixels"], high_batch=b["batch"], high_seed=b["seed"])
        configs[key] = cfg
    return configs


def main(source, hand, lower, prior, last, out):
    public, _, _, parts = plan(source)
    seal(prior/"selected", SELECTED)
    s = array(prior/"selected/selection.npz")
    seal(last/"selected", MASKS)
    d = array(last/"selected/masks.npz")
    for k in ("ids", "group", "part"):
        same(d[k], s[k])
    ids = d["ids"]
    same(parts[ids], d["part"])
    same([public[i]["sha"] for i in ids], d["sha"])
    same(d["C"], s["kind"] == "single")
    d["D"] = s["kind"] == "direct"
    d["All"] = np.ones(len(ids), bool)
    same([int(d[k].sum()) for k in PANELS], [66, 17, 20, 83, 609])
    require(len(set(ids)) == len(set(d["sha"])) == 609 and not (d["D"] & d["C"]).any()
            and not ((d["R"] | d["X"]) & ~d["C"]).any(), "membership")
    coverage = {}
    for k in PANELS:
        v = d[k]
        coverage[k] = dict(n=int(sum(v)), groups=len(set(d["group"][v])),
                           parts={p: int(sum((d["part"] == p) & v)) for p in PARTS})
    cfg = profiles(source, hand, lower)
    out.mkdir()
    np.savez(out/"roster.npz", **{k: d[k] for k in PANELS+("ids", "part", "group", "sha")})
    dump(out/"coverage.json", dict(panels=coverage, profiles=cfg))
    dump(out/"seal.json", dict(plan=digest(DESIGN), code=digest(Path(__file__)), source=MASKS,
         files={k: digest(out/k) for k in ("roster.npz", "coverage.json")}))
    print(coverage, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=6, type=Path)
    main(*cli.parse_args().paths)
