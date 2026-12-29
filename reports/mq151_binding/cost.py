"""MQ151 post-hoc segmentation ablation. Run cost.py RUNS TRIAL NEW.

Rebuild decision inputs from pre-segmentation routes. Report single-question
and two-frame scores for frozen and retrained policies on original folds.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts"))
from mq8_data import dump, digest
from mq77_inputs import load, seal
from mq77_policy import require
from mq127_routes import ROUTES
import mq151_data as data
import mq151_rank as rank
import mq151_stats as stats
from mq151_run import version
from robust import PIN


def rebuild(root):
    old = data.run(root, "109_select")/"selection"
    src = data.run(root, "126_pool")/"selected"
    seal(old, data.PIN)
    seal(src, ROUTES)
    rows = []
    for raw, r in zip(load(old/"choices.json"), load(src/"routes.json"), strict=True):
        p = raw["selected"]["P"]
        require(raw["sha"] == r["sha"] and raw["boxes"] == r["boxes"]
                and raw["regions"] == r["regions"] and p == r["plans"]["PT"]["rank"], "alignment")
        base = [p, r["B"][p] if p is not None else 0]
        require(base[1] == r["plans"]["PT"]["B"], "geometry")
        rows.append(data.visual(raw, r["boxes"], r["regions"]["local"], r["B"], base, base,
                                fee=0, region=r["regions"]["same"]))
    return rows


def main(root, trial, out):
    meta = seal(trial/"fit", PIN)
    require(meta["code"] == version(), "scorer revision")
    seal(trial/"inputs", meta["inputs"])
    geom = rebuild(root)
    old = load(trial/"inputs/inputs.json")["visor"]
    refs, pairs = data.visor_truth(root, old)
    require(len(geom) == len(old) == 764 and sum(x["fee"] for x in geom) == 0, "cost")
    out.mkdir()
    train, heads = rank.train(geom, refs, {})
    locked = load(trial/"fit/heads.json")["visor"]
    fixed = []
    for i, (x, previous) in enumerate(zip(geom, old, strict=True)):
        require(all(x[k] == previous[k] for k in ("sha", "votes", "scores", "region", "hands", "boxes"))
                and x["base"][0] == previous["base"][0], "changed inputs")
        fixed.append(rank.decide(x, locked[str(refs[i]["fold"])]))
    dump(out/"actions.json", dict(new=train["visor"], fixed=fixed, heads=heads))
    dump(out/"seal.json", dict(parent=PIN, code=digest(Path(__file__)),
                               plan=digest(Path(__file__).with_name("ablation.md")),
                               files={"actions.json": digest(out/"actions.json")}))
    original = load(trial/"fit/answers.json")["visor"]
    obs = load(out/"actions.json")
    totals, singles, paired = {}, {}, {}
    idx = np.array(pairs)
    owners = np.array([r["group"] for r in refs])
    for name, decisions in (("paid", original), ("frozen", obs["fixed"]), ("refit", obs["new"])):
        for k in ("AWJF" if name == "paid" else "AJF"):
            v = np.zeros((len(refs), 3), bool)
            for i, row in enumerate(decisions):
                v[i] = stats.hit(refs[i], row[k])
            key = name+"_"+k
            singles[key] = v[:, 2]
            paired[key] = v[idx, 2].all(1)
            totals[key] = v.sum(0).tolist()+[int(paired[key].sum())]
    require(totals["paid_A"][2:] == [261, 57] and totals["paid_J"][2:] == [286, 70]
            and totals["refit_A"] == totals["frozen_A"], "control counts")
    contrasts = {}
    for x, y in (("paid_J", "paid_A"), ("paid_J", "paid_W"), ("refit_J", "refit_A"),
                 ("refit_J", "paid_A"), ("refit_J", "paid_J"), ("frozen_J", "paid_J")):
        contrasts[x+"-vs-"+y] = dict(single=stats.contrast(singles[x], singles[y], owners),
                                      pair=stats.contrast(paired[x], paired[y], owners[idx[:, 0]]))
    dump(out/"cost.json", dict(seal=digest(out/"seal.json"), scores=totals, contrast=contrasts,
                               changed=sum(x["base"] != y["base"] for x, y in zip(geom, old))))
    print("object, hand, joint, paired", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "trial", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    main(a.root, a.trial, a.out)
