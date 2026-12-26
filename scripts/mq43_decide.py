"""Blind decisions on MQ8 history, new MQ39 hands or existing MQ34 lower outputs.

mq43_decide.py history MQ16 MQ8 MQ30_FIT MQ42_STREAM NEW
For hand append --target MQ39_CAPTURE Q4 Q8 --prior MQ37_RUN
For lower append --target MQ33_CAPTURE Q4 Q8 --lower MQ31_RUN MQ32_RUN
Smoke validates capture and output only. Scoring is a separate command.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import checked, digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import plan, LOWER
from mq34_joint import apply, frozen, reconstruct, FIT, METHODS, MODELS
from mq34_target import evidence
from mq34_views import lower as lower_jobs, SCENES
from mq34_vlm import binding
from mq35_swap import pool
from mq42_policy import review
from mq42_stream import request
from mq43_views import hands, hand_binding, decode, source, HANDS

STREAM = "57e6b51b3edf7f7ae4e61eb12e051a02c117439308bbddc15fb5c99526c19999"
BRANCHES = {"history": ("original",), "hand": HANDS, "lower": SCENES}


def identity():
    here = Path(__file__).parent
    return dict(source=source(), readout=FIT, stream=STREAM, files={
        k: digest(here/("mq"+k+".py")) for k in ("34_joint", "34_views", "34_target",
        "34_vlm", "35_swap", "42_policy", "42_stream", "43_decide", "43_score")})


def thresholds(stream, key, hand_folds):
    verify(stream, {"seal.json": STREAM})
    verify(stream, load(stream/"seal.json"))
    with np.load(stream/(key+".npz"), allow_pickle=False) as file:
        cuts, selected = file["cut_standard"], file["standard"]
    require(cuts.shape == selected.shape == (240, 4) and np.isfinite(cuts).all()
            and (cuts >= 0).all() and set(hand_folds) == set(range(4)), "thresholds")
    tab = np.stack([cuts[hand_folds == k][0] for k in range(4)])
    require(np.array_equal(tab[hand_folds], cuts), "not a per-fold rule")
    return tab, selected


def decisions(data, params, table, ids, folds, observations):
    a, u, h = observations
    out = apply(data, params, ids, folds, a, u, h)
    s = data["H"][np.searchsorted(data["index"], ids)]
    f = folds[ids]
    w = np.stack([params[f"fold{k}_M"] for k in range(4)])[f]
    v = s[:, [0, 0, 1, 1]]*w[:, :, 0]+h[:, None]*u[:, [0, 1, 0, 1]]*w[:, :, 1]+w[:, :, 2]
    v[h == 0] = s[h == 0].mean(1, keepdims=True)
    require(np.array_equal(sign(v), out["M"]), "M replay")
    selected = np.array([[request(v[i, j], table[k, j], h[i] != 0)
                          for j in range(4)] for i, k in enumerate(f)])
    out.update(selected=selected, stream=review(v, selected, 1), color=sign(pool(v, 1)))
    require(all(np.array_equal(out[k][h == 0], out["H"][h == 0])
                for k in (*METHODS, "stream", "color")), "fallback")
    return out


def observations(kind, mode, jobs, details, expected, folder):
    seal = load(folder/"seal.json")
    require(set(seal["files"]) == {"config.json", "logits.jsonl"}, "files")
    verify(folder, seal["files"])
    require(load(folder/"config.json")["binding"] == expected, "capture or runtime mismatch")
    raw = checked(folder, "logits.jsonl", "seal.json")
    require(seal["n"] == len(jobs) == (20 if mode == "smoke" else 240 if kind == "hand" else 369)
            and seal["inputs"] == len(raw), "incomplete outputs")
    values = decode(jobs, details, raw) if kind == "hand" else evidence(jobs, raw, details)
    return values, dict(seal=digest(folder/"seal.json"), **{k: seal[k] for k in
                        ("inputs", "total_seconds", "inference_seconds", "peak_bytes")})


def run(kind, base, archive, fit, stream, out, target=None, prior=None, lower=None):
    require(__debug__ and ((kind == "history" and not (target or prior or lower))
            or (kind == "hand" and target and prior and not lower)
            or (kind == "lower" and target and lower and not prior)), "arguments")
    start = identity()
    public, idx, folds, parts = plan(base)
    mode, sources, files = "history", {}, {}
    if target:
        capture, *folders = target
        if kind == "hand":
            mode, jobs, details = hands(base, archive, prior, capture)
        else:
            mode, jobs = lower_jobs(*lower, capture, public, idx)
            details = checked(capture, "diagnostics.jsonl", "seal.json")
        ids = np.array([j[0] for j in jobs])
        require(mode in ("smoke", "full") and len(np.unique(ids)) == len(ids), "mode")
        sources["capture"] = digest(capture/"seal.json")
    out.mkdir()
    common = {}
    for number, key in enumerate(MODELS):
        data, params = frozen(fit, key)
        hand = data["index"][data["marked"]]
        table, old = thresholds(stream, key, folds[hand])
        if not target:
            ids = hand
            obs = dict(original=reconstruct(archive, key, public, idx, ids))
        else:
            expected = (hand_binding if kind == "hand" else binding)(key, archive, capture, mode)
            obs, sources[key] = observations(kind, mode, jobs, details, expected, folders[number])
        reference = hand if kind != "lower" else np.flatnonzero(np.isin(parts, LOWER))
        require((np.isin(ids, reference).all() if mode == "smoke" else np.array_equal(ids, reference))
                and set(obs) == set(BRANCHES[kind]), "cohort or branch")
        for name, values in obs.items():
            result = decisions(data, params, table, ids, folds, values)
            require(np.array_equal(common.setdefault(name, (ids, result["h"])), (ids, result["h"])),
                    "different geometry")
            if kind == "history":
                require(np.array_equal(result["selected"], old) and all(np.array_equal(
                    result[m], data[m]) for m in METHODS if m != "H"), "historical decisions")
            path = out/(name+"_"+key+".npz")
            np.savez(path, **result)
            files[path.name] = digest(path)
            print(key, name, mode, len(ids), "paired", int((result["h"] != 0).sum()),
                  "requests", int(result["selected"].sum()), flush=True)
    require(start == identity(), "code drift")
    dump(out/"seal.json", dict(kind=kind, mode=mode, code=start, files=files, inputs=sources,
                               subject_verified=False, fallback="H"))
    verify(out, files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=BRANCHES)
    for k in ("base", "archive", "fit", "stream", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--target", nargs=3, type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--lower", nargs=2, type=Path)
    run(**vars(parser.parse_args()))
