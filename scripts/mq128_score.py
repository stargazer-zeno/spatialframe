"""Score locked HICO training routes on full panels after closing both policies.

python -B scripts/mq128_score.py RUN PIN MQ90 MQ110 NEW_JSON
Produces per-noun aggregate changes and two fallback reports. No pooling of panels.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq23_join import iou
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_auto import LABELS, verify
from mq90_score import SIZES, LOCKED, paired, SEED
from mq106_inputs import DINO
import mq128_replay as reader

BASE = "1d6f858ef4516a001309a8074d35da02e8e95faaca3bb139989268c1afa3b9d6"
KEYS = reader.routes.KEYS
METRICS = ("object", "side", "joint")


def outcome(box, target, side, proxy):
    require(side in (-1, 1) and proxy in (-1, 1), "side")
    overlap = iou(box, target) if box is not None else 0.
    obj, correct = int(overlap >= .5), int(side == proxy)
    return (obj, correct, obj*correct), overlap


def collect(run, pin, previous):
    info = seal(run/"blind", pin)
    meta = seal(run/"selected", info["selected"])
    require(info["code"] == digest(Path(reader.__file__)) and meta["protocol"] == digest(reader.routes.PLAN)
            and meta["code"] == digest(Path(reader.routes.__file__)), "lock")
    seal(previous/"locked", LOCKED)
    seal(previous/"replay", DINO)
    files = [run/"selected/routes.json", run/"blind/outputs.json", previous/"locked/decisions.json",
             previous/"replay/decisions.json", previous/"locked/evidence.json"]
    panels = {tag: [] for tag in SIZES}
    for r, z, base, detected, gt, t in zip(*map(load, files),
            load(previous/"corrected/labels.json", LABELS), strict=True):
        verify(gt, base, detected)
        group = panels[z["panel"]]
        require(r["sha"] == z["sha"] == base["sha"] and r["name"] == base["name"]
                and base["panel"] == z["panel"] and base["i"] == z["i"] == len(group)
                and base["linked"] and gt["obj"] is not None, "alignment")
        for m in MODELS:
            require(z["fallback"][m] == base[m]["L"] and z["answers"][m] == reader.sides(r, base[m]["L"]),
                    "fallback")
        group.append((r, z["answers"], gt["obj"], t["y"]))
    return panels


def delta(a, b):
    d = np.asarray(a, int)-np.asarray(b, int)
    return dict(gain=int(sum(d > 0)), harm=int(sum(d < 0)), net=int(d.sum()))


def summary(rows, n, groups, prior):
    names = np.asarray([r["name"] for r, *_ in rows])
    wrist = np.asarray([bool(r["slot"]) for r, *_ in rows])
    require(len(names) == n and len(set(names)) == groups, "denominator")
    report = dict(n=n, nouns=groups, iou={}, models={})
    for m in MODELS:
        hits, stats, changes = {}, {}, {}
        for key in KEYS:
            observations = [outcome(r["boxes"][key], target, a[m][key], y) for r, a, target, y in rows]
            hits[key] = np.array([s for s, _ in observations], dtype=int)
            stats[key] = hits[key].sum(axis=0).tolist()
            vals = np.array([x for _, x in observations])
            if key == "P":
                base = vals
            report["iou"][key] = dict(mean=float(vals.mean()))
            if key in ("Top", "P"):
                code = "F" if key == "Top" else "P"
                require(stats[key] == prior[m]["wrist"]["pose"][code]["count"], "MQ110")
                continue
            changed = np.array([r["boxes"][key] != r["boxes"]["P"] for r, *_ in rows])
            report["iou"][key].update(up=int(sum(vals > base)), down=int(sum(vals < base)),
                    changed=int(sum(changed)), mean_change=float((vals-base).mean()))
            now, before = hits[key], hits["P"]
            require(np.array_equal(now[:, 1], before[:, 1]) and np.array_equal(now[~changed], before[~changed]),
                    "fixed side")
            joint = paired(now[:, 2], before[:, 2], np.ones(n), names)
            by_name = {}
            for name in sorted(set(names[changed])):
                idx = names == name
                by_name[str(name)] = dict(n=int(sum(idx)), changed=int(sum(idx & changed)),
                    object=delta(now[idx, 0], before[idx, 0]), joint=delta(now[idx, 2], before[idx, 2]))
            joint["max_delete_net"] = max(int((now[names != k, 2]-before[names != k, 2]).sum())
                                          for k in set(names))
            via = {}
            for label, mask in (("wrist", wrist), ("fallback", ~wrist)):
                via[label] = dict(n=int(sum(mask)), changed=int(sum(mask & changed)),
                                  object=delta(now[mask, 0], before[mask, 0]),
                                  joint=delta(now[mask, 2], before[mask, 2]))
            changes[key] = dict(object=delta(now[:, 0], before[:, 0]), joint=joint, route=via, by_noun=by_name)
        report["models"][m] = dict(hits=stats, changes=changes)
    return report


def main(run, pin, previous, baseline, out):
    rows = collect(run, pin, previous)
    original = load(baseline/"results.json", BASE)
    require(original["pins"]["choices"] == reader.routes.OLD and original["order"] == list(METRICS), "base")
    panels = {tag: summary(rows[tag], n, groups, original["panels"][tag]) for tag, (n, groups) in SIZES.items()}
    result = dict(panels=panels, metrics=METRICS, pin=pin, protocol=digest(reader.routes.PLAN),
                  historical=BASE, code=digest(Path(__file__)), seed=SEED, draws=10000,
                  split="exposed_hico_training", evidence_verified=False)
    dump(out, result)
    for k, v in panels.items():
        print(k, [v["models"][m]["hits"] for m in MODELS])
        print(v["iou"])
    print(digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "pin", "previous", "baseline", "out"):
        p.add_argument(k, type=str if k == "pin" else Path)
    main(**vars(p.parse_args()))
