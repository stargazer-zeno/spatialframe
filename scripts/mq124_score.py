"""Check frozen MQ124 interventions and score only when a KV prediction moved.

python -B scripts/mq124_score.py MQ16 MQ122 RUN BLIND_PIN NEW_JSON
Training-only aggregate changes and common-support comparisons are public.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import answers, SEED, REPS
from mq121_score import contrast, summary
from mq122_score import transitions
from mq123_frozen import S
import mq124_replay as replay
from mq124_inputs import ARMS, PLAN

same = np.testing.assert_array_equal


def frozen(base, run, pin):
    meta = seal(run/"blind", pin)
    require(meta["code"] == digest(Path(replay.__file__)), "replay version")
    info = seal(run/"selected", meta["selected"])
    require(info["plan"] == digest(PLAN), "protocol")
    d = array(run/"selected/measures.npz")
    trial = array(run/"blind/votes.npz")
    seal(base/"blind", S)
    ref = array(base/"blind/decisions.npz")
    same(trial["ids"], d["ids"])
    same(ref["ids"], d["ids"])
    gap = d["h"] == 0
    active = gap & (d["M"] != 0)
    v = dict(B=ref["values"])
    changed = {}
    for k in ARMS:
        apply = gap & (d[k] != 0)
        require(not (apply & ~active).any(), "scope")
        same(trial[k], np.where(apply[:, None], d[k][:, None], v["B"]))
        same(trial[k+"_cost"], ref["costs"]*(~apply[:, None]))
        v[k] = trial[k]
        changed[k] = (v[k] != v["B"]).sum(0).tolist()
    return d, v, changed


def compare(a, b, y, groups, ci=False):
    return dict(models=[contrast(z, w, y, groups, ci) for z, w in zip(b.T, a.T, strict=True)],
                shared=transitions(a, b, y, groups, ci=ci))


def score(d, votes, y):
    gap = d["h"] == 0
    active = gap & (d["M"] != 0)
    panels = {}
    for key, mask in dict(all=np.ones(len(y), bool), gap=gap, active=active).items():
        g, truth = d["group"][mask], y[mask]
        preds = {k: v[mask] for k, v in votes.items()}
        panels[key] = dict(n=len(g), groups=len(set(g)), scores={k: summary(v, truth) for k, v in preds.items()},
             changes={k: compare(preds["B"], preds[k], truth, g, key == "all") for k in ARMS})
    controls = {}
    for k in ("H", "W"):
        common = active & (d[k] != 0)
        controls[k] = dict(n=int(common.sum()), differs=int(sum(common & (d[k] != d["M"]))),
                           comparison=compare(votes[k][common], votes["M"][common], y[common],
                                              d["group"][common]) if common.any() else None)
    return dict(panels=panels, common=controls, seed=SEED, draws=REPS)


def main(source, base, run, pin, out):
    d, votes, changed = frozen(base, run, pin)
    result = dict(protocol=digest(PLAN), blind=pin, reference=S, changed=changed, evidence_verified=False,
                  split="exposed_mirrorqa_train", scored=False)
    if any(changed["M"]):
        y, photos = answers(source, d["ids"])
        require(photos == set(d["sha"]), "images")
        result.update(scored=True, **score(d, votes, y))
        print(result["panels"]["all"]["scores"])
        print(result["panels"]["active"]["scores"])
    dump(out, result)
    print(changed, digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base", "run", "pin", "out"):
        p.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(p.parse_args()))
