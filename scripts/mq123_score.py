"""Score frozen MQ123 predictions, paired changes and exact random allocation.

python -B scripts/mq123_score.py MQ16 MQ121 MQ122 RUN SELECTED_PIN P_PIN D85_PIN NEW_JSON
Only 609 previously exposed training answers are decoded after the freeze checks.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq77_policy import require
from mq101_audit import answers, REPS, SEED
from mq121_score import contrast, summary
from mq122_score import transitions
from mq123_inputs import PARTS, PLAN
from mq123_frozen import frozen, request_masks, NAMES
from mq123_random import control

PAIRS = ("P-S", "D85-S", "P-D85")


def scopes(d):
    masks = request_masks(d["state"])
    s, p = masks["D85"], masks["P"]
    result = dict(all=np.ones(len(s), bool), single=s, partial=p, none=s & ~p)
    for k in PARTS:
        sub = s & (d["part"] == k)
        result[k] = sub
        result[k+"_partial"] = sub & p
        result[k+"_none"] = sub & ~p
    return result


def panel(d, mask, truth, interval):
    y, g = truth[mask], d["group"][mask]
    require(len(y) > 0, "empty scope")
    predictions = {k: d[k][mask] for k in ("S", "P", "D85")}
    scores = {k: summary(v, y) for k, v in predictions.items()}
    changes = {}
    for pair in PAIRS:
        new, old = [predictions[k] for k in pair.split("-")]
        changes[pair] = dict(models=[contrast(b, a, y, g, interval)
                                     for a, b in zip(old.T, new.T, strict=True)],
                             shared=transitions(old, new, y, g, ci=interval))
    return dict(n=len(y), groups=len(set(g)), scores=scores, changes=changes,
                direct_tokens=d["extra"][mask & request_masks(d["state"])["D85"]].sum(0).tolist())


def main(source, prior, base, run, selected, p, d85, out):
    d, budget, pins = frozen(prior, base, run, selected, p, d85)
    y, _ = answers(source, d["ids"])
    panels = {name: panel(d, mask, y, name in ("all", "single", "partial", "none", *PARTS))
              for name, mask in scopes(d).items()}
    baseline = panels["all"]["scores"]["S"]
    require(baseline["correct"] == [471, 478, 466] and baseline["failed"] == 72, "previous run")
    random = control(d, y)
    delta = panels["all"]["changes"]["P-S"]["shared"]
    for j, k in enumerate(NAMES+("fewer_failed",)):
        require(random["marginal"][k]["actual"] == (delta["correct_delta"]+[-delta["net"]])[j],
                "random control")
    result = dict(protocol=digest(PLAN), selected=selected, pins=pins, budget=budget, seed=SEED, draws=REPS,
                  split="exposed_mirrorqa_train", evidence_verified=False, models=NAMES, panels=panels,
                  control=random)
    dump(out, result)
    print(panels["all"]["scores"])
    print(random["joint"], digest(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prior", "base", "run", "selected", "p", "d85", "out"):
        cli.add_argument(name, type=str if name in ("selected", "p", "d85") else Path)
    main(**vars(cli.parse_args()))
