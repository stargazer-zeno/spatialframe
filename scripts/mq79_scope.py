"""Post-hoc MQ79 audit of conditioning on two stable directions.

python -B scripts/mq79_scope.py RUN CAPTURE NEW_JSON
Read only sealed training outputs, preserving main policies and their gates.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import dump, read, digest
from mq61_score import array
from mq77_inputs import MODELS, seal
from mq77_policy import require, sign
from mq79_score import pairs


def unilateral(d):
    """Hold the question and pose mapping fixed. Check one channel at a time."""
    a = d["axis"]
    h, t = d["Hraw"], d["Traw"]
    mult = d["polarity"] * d["h"]
    raw = dict(H=h, T=t, C=d["Craw"], head=d["headraw"], low=sign(d["vertical"]),
               right=np.ones_like(a), left=-np.ones_like(a),
               semantic=np.where(a == 1, h, t))
    return {k: z*mult for k, z in raw.items()}


def mirror_status(scores, d):
    a = np.asarray([r["logits"] for r in scores])
    require(a.shape == (len(d["h"]), 2, 4, 2), "order check")
    raw = (a[:, :, :, 1]-a[:, :, :, 0]).reshape(len(a), 2, 2, 2)*[1, -1]
    vote = sign(raw.mean(3))
    agree = (sign(raw[..., 0])*sign(raw[..., 1]) == -1).any(axis=(1, 2))
    out = {}
    for j, k in enumerate(("H", "T")):
        z = vote[:, 0, j]*vote[:, 1, j]
        np.testing.assert_array_equal(z < 0, d[k+"raw"] != 0)
        out[k] = dict(tie=int((z == 0).sum()), stable=int((z < 0).sum()), same=int((z > 0).sum()))
    rev = d["reverse"]
    out["reverse"] = dict(n=int(rev.sum()), one=int((rev & d["one"]).sum()),
                          any_option_conflict=int((rev & agree).sum()))
    return out


def run(root, capture, out):
    src = root/"decisions"
    config = seal(src, digest(src/"seal.json"))
    seal(capture, config["capture"])
    d = array(src/"decisions.npz")
    y = array(root/"scored/reference.npz")
    index = d["ix"]
    live = d["live"]
    ask = d["axis"] != 0
    masks = dict(main=live, rest=ask & ~live, one=ask & d["one"], multi=ask & ~d["one"],
                 requested=ask, board=d["category"] == "board", step=d["category"] == "step",
                 person=d["category"] == "person")
    require((live & ~ask).sum() == 0 and ask.sum() == 67 and live.sum() == 25, "frozen cohorts")
    arms = unilateral(d)
    for k, v in arms.items():
        np.testing.assert_array_equal(v[live], d[k][live])
    models = {}
    for key in MODELS:
        base = array(root/"scored"/(key+".npz"))["M"]
        summaries = {}
        for name, arm in arms.items():
            new = base.copy()
            new[index] = np.where(arm != 0, arm, base[index])
            details = {}
            for tag, m in masks.items():
                ids = index[m]
                details[tag] = dict(n=len(ids), used=int((arm[m] != 0).sum()),
                     baseline=int((base[ids] == y["y"][ids]).sum()),
                     hits=int((new[ids] == y["y"][ids]).sum()),
                     gain=int(((new[ids] == y["y"][ids]) & (base[ids] != y["y"][ids])).sum()),
                     harm=int(((new[ids] != y["y"][ids]) & (base[ids] == y["y"][ids])).sum()))
                r = details[tag]
                require(r["hits"]-r["baseline"] == r["gain"]-r["harm"], "transition counts")
            for tag in ("all", "rare"):
                mask = y[tag]
                r = pairs(new, base, y["y"], y["groups"], mask, tag == "all")
                r["used"] = int((mask[index] & (arm != 0)).sum())
                r["hits"] = int((new[mask] == y["y"][mask]).sum())
                details[tag] = r
            require(details["all"]["net"] == details["requested"]["hits"]
                    -details["requested"]["baseline"], "outside scope")
            summaries[name] = details
        models[key] = summaries
        print(key, {k:(s["all"]["used"], s["all"]["gain"], s["all"]["harm"],
                      s["rest"]["hits"]-s["rest"]["baseline"]) for k,s in summaries.items()})
    a, b, target = arms["head"], arms["C"], y["y"][index]
    joint = (a != 0) & (b != 0)
    cross = dict(n=int(joint.sum()), agree=int(((a == b) & joint).sum()),
                 both_wrong=int(((a != target) & (b != target) & joint).sum()),
                 only_head=int(((a == target) & (b != target) & joint).sum()),
                 only_C=int(((b == target) & (a != target) & joint).sum()))
    mirror = mirror_status(read(capture/"scores.jsonl"), d)
    dump(out, dict(cross=cross, mirror=mirror, models=models))
    print(cross, mirror)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "capture", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
