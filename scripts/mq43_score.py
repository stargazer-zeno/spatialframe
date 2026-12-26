"""Score full MQ43 outputs only after both models have been sealed.

Usage: python -B scripts/mq43_score.py MQ16 MQ8 MQ37_RUN DECISIONS NEW_JSON
Historical replay describes known hands. No smoke scores or test answers.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import components, labels, LOWER, plan
from mq34_stats import effect, score
from mq39_inputs import rows
from mq39_track import state_of
from mq41_score import bootstrap
from mq43_decide import BRANCHES, MODELS, METHODS, identity


def transition(old, new, truth, draws):
    a, b = old == truth[:, None], new == truth[:, None]
    was, now = a.all(1), b.all(1)
    wrong = ~a.any(1)
    return dict(gained=(~a & b).sum(0).tolist(), hurt=(a & ~b).sum(0).tolist(),
                wrong_to_all=int((wrong & now).sum()), wrong_to_any=int((wrong & b.any(1)).sum()),
                all_to_none=int((was & ~b.any(1)).sum()), lost_all_status=int((was & ~now).sum()),
                mean=effect(*draws, b.mean(1), a.mean(1)), all=effect(*draws, now, was))


def score_one(bundle, base, truth, groups):
    draws = bootstrap(groups)
    result = {}
    for name, d in bundle.items():
        h = d["h"]
        control = score(d, truth, groups)
        extras = {}
        for k in ("stream", "color"):
            p = d[k]
            hit = p == truth[:, None]
            extras[k] = dict(mean=float(hit.sum()/4), all=int(hit.all(1).sum()),
                             extra=float(d["selected"].sum()/4) if k == "stream" else int((h != 0).sum()),
                             unanswered=int((p == 0).sum()), versus_M=transition(d["M"], p, truth, draws))
        result[name] = dict(frozen=control, review=extras, original_wrong_all=int(
            (~(d["M"] == truth[:, None]).any(1)).sum()),
            versus_reference=transition(bundle[base]["M"], d["M"], truth, draws))
    return result


def validate_seal(folder):
    seal = load(folder/"seal.json")
    kind, mode = seal["kind"], seal["mode"]
    require((kind, mode) in (("history", "history"), ("hand", "full"), ("lower", "full")),
            "not a complete study")
    expected = {k+"_"+m+".npz" for k in BRANCHES[kind] for m in MODELS}
    require(seal["code"] == identity() and set(seal["files"]) == expected
            and seal["subject_verified"] is False and seal["fallback"] == "H", "binding")
    if kind != "history":
        require(set(seal["inputs"]) == {"capture", *MODELS}, "missing capture")
    verify(folder, seal["files"])
    return kind


def read(folder, kind, ids):
    result, geometry = {}, {}
    for key in MODELS:
        bundle = {}
        for name in BRANCHES[kind]:
            with np.load(folder/(name+"_"+key+".npz"), allow_pickle=False) as f:
                d = dict(f)
            require(np.array_equal(d.pop("index"), ids), "wrong cohort")
            h, selected = d["h"], d["selected"]
            require(h.shape == ids.shape and np.isin(h, (-1, 0, 1)).all()
                    and np.array_equal(geometry.setdefault(name, h), h), "geometry")
            require(selected.dtype == bool and selected.shape == (len(ids), 4)
                    and not selected[h == 0].any(), "review guard")
            for k in (*METHODS, "stream", "color"):
                require(d[k].shape == selected.shape and np.isin(d[k], (-1, 0, 1)).all()
                        and np.array_equal(d[k][h == 0], d["H"][h == 0]), "decision")
            require(np.array_equal(d["stream"], np.where(selected, d["color"], d["M"])), "review")
            bundle[name] = d
        result[key] = bundle
    return result


def run(base, archive, prior, folder, out):
    kind = validate_seal(folder)
    public, idx, _, parts = plan(base)
    if kind == "lower":
        ids = np.flatnonzero(np.isin(parts, LOWER))
        groups = {k: parts[ids] == k for k in LOWER}
        groups["lower"] = np.ones(len(ids), bool)
        reference, main = "frame", "question"
    else:
        cohort = rows(base, archive, prior, "full")
        ids = np.array([r[0] for r in cohort])
        state = np.array([state_of(r[2], r[1]["size"]) for r in cohort])
        groups = dict(hand=np.ones(len(ids), bool), single=abs(state) == 1, paired=state == 3)
        reference, main = "original", "recover"
    bundle = read(folder, kind, ids)
    if kind == "hand":
        for d in bundle.values():
            before, after = d["original"], d["recover"]
            changed = after["h"] != before["h"]
            require((~changed | groups["single"]).all(), "invalid recovery")
            for k in before:
                require(np.array_equal(after[k], np.where(changed if k == "h" else changed[:, None],
                        d["track"][k], before[k])), "recovery rule")
    truth = labels(idx, LOWER if kind == "lower" else ("hand",))[ids]
    clusters = components(public, idx)[ids]
    results = {}
    for part, mask in groups.items():
        results[part] = {m: score_one({k: {f: v[mask] for f, v in d.items()} for k, d in b.items()},
                                      reference, truth[mask], clusters[mask]) for m, b in bundle.items()}
    gate = None if kind == "history" else all(
        results[kind][m][main]["versus_reference"][k]["ci"][0] > 0
        for m in MODELS for k in ("mean", "all"))
    dump(out, dict(kind=kind, reference=reference, passed=gate, conditional=True,
                   seal=digest(folder/"seal.json"), results=results))
    print(kind, len(ids), "rows, conditional only", gate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "prior", "folder", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
