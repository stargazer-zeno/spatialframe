"""Score MQ161 after both backbones' frozen decisions have been checked.

python -B scripts/mq161_score.py RUNS BLIND PIN NEW_JSON
Only joins the original training answers. Reports grouped statistics, never rows.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from mq8_data import DATA, digest
from mq30_data import decode, plan
from mq61_score import array
from mq77_inputs import load, seal, VIEWS, TRAIN
from mq77_policy import require, sign, order
from mq150_data import run
from mq158_score import Interval, SEED, REPS
from mq161_evidence import PRIOR, same, MODELS
from mq161_lock import signature, BLIND

OUTCOMES = "b0680a625c0eacec8b342312a03d03f94f0b8e7adb570bcf3eab1bf4348a866c"


def opportunity(a, b, truth):
    """Partition binary questions, excluding missing answers from all four cells."""
    require(a.shape == b.shape == truth.shape and np.isin(truth, (-1, 1)).all()
            and np.isin([a, b], (-1, 0, 1)).all(), "domain")
    valid = (a != 0) & (b != 0)
    x, y = a == truth, b == truth
    both, fix, loss, fail = [int((valid & c).sum()) for c in (x & y, ~x & y, x & ~y, ~x & ~y)]
    missing = int((~valid).sum())
    require(both+fix+loss+fail+missing == len(a), "missed cells")
    return dict(n=len(a), both=both, correctable=fix, vulnerable=loss, both_wrong=fail,
                missing=missing, net=fix-loss)


def factors(action, h, ref, y):
    """A positive h means the second wrist is anatomical right."""
    require(action.shape == h.shape == ref.shape == y.shape and
            np.isin([h, ref, y], (-1, 1)).all() and np.isin(action, (-1, 0, 1)).all(), "factor")
    live = action != 0
    act, side = action == y*ref, h == ref
    both, wrong_a, wrong_h, cancel = [int((v & live).sum()) for v in
                                       (act & side, ~act & side, act & ~side, ~act & ~side)]
    require(both+cancel == (action*h == y).sum(), "cancelled errors")
    return dict(n=len(y), both=both, action=wrong_a, mapping=wrong_h, cancel=cancel,
                missing=int((~live).sum()), correct=both+cancel)


def hico(runs, pred):
    ref = run(runs, "61_route")/"input/train.npz"
    require(digest(ref) == TRAIN, "wrist reference")
    archive = run(runs, "77_repair")/"data"
    require(seal(archive, OUTCOMES)["source"] == TRAIN, "old observations")
    z = array(ref)
    results = {}
    for k, (part, src) in enumerate((("source", "57_factor"), ("transfer", "60_transfer"))):
        photos = load(run(runs, src)/"blind/views.json", VIEWS[k])
        ix = z["block"] == k
        row = z["row"][ix]
        require(len(set(row)) == len(row) == (84, 114)[k], "aligned rows")
        same([photos[i]["sha"] for i in row], z["sha"][ix])
        h = pred[part+"_pose"]
        same(h[row], z["h"][ix])
        good = z["located"][ix].astype(bool)
        paired = int(np.count_nonzero(h))
        require(len(photos) == len(h) and paired == (84, 128)[k], "cohort")
        panel = dict(n=len(h), dual=paired, no_pair=len(h)-paired,
                     no_reference=paired-len(row), matched=len(row), close=int(good.sum()))
        for m in MODELS:
            old = array(archive/f"{m}_{k}_out.npz")
            for name in ("sha", "y", "ref", "located", "noun"):
                same(z[name][ix], old[name])
            act = pred[part+"_"+m][row]
            same(act, sign(order(z[m][ix]).mean(1)))
            same(act*h[row], old["answers"][:, 0])
            same(h[row], old["pose"])
            panel[m] = {key: factors(act[mask], h[row][mask], old["ref"][mask], old["y"][mask])
                        for key, mask in (("aligned", np.ones(len(row), bool)), ("close", good),
                                          ("uncertain", ~good))}
        results[part] = panel
    return results


def groups(d):
    kind, part = d["kind"], d["part"]
    use = kind != "original"
    masks = dict(total=np.ones(len(use), bool), outside=use, lower=use & (part != "hand"),
                 hands=use & (part == "hand"), feet=use & (part == "foot"), legs=use & (part == "leg"))
    masks.update({k: kind == k for k in sorted(set(kind.tolist()))})
    masks.update({"geometry_"+k: (kind == "geometry") & (d["confirm"] == k)
                  for k in sorted(set(d["confirm"][kind == "geometry"].tolist()))})
    return masks


def markers(d, m, a, y):
    orig = d["kind"] == "original"
    result = {}
    color = sign(d[m+"_screen"]).prod(axis=1)
    for part in ("all", "hand", "foot", "leg"):
        ask = orig if part == "all" else orig & (d["part"] == part)
        result[part] = {}
        for k, v in (("same_color_choice", color == 1), ("reversal", color == -1),
                     ("tie", color == 0), ("confirmed_order", d["match"] == "same"),
                     ("order_reversal", d["match"] == "opposite"),
                     ("unknown_order", ~np.isin(d["match"], ("same", "opposite")))):
            ok = ask & v
            result[part][k] = [int(ok.sum()), int(((a != y) & ok).sum())]
    return result


def contrast(ci, new, before):
    rec = ci.compare(new, before)
    rec["net"] = rec["fixed"]-rec["harmed"]
    rec["correct"] = int(new.sum())
    return rec


def statistics(d, m, y, choices, weights, masks):
    a = choices["full"]
    old = a == y
    b = sign(d[m+"_multi2"])
    gain = (b == y).astype(int)-old.astype(int)
    result = dict(opportunities={}, policies={}, ratings={}, paired={}, markers=markers(d, m, a, y))
    for name, mask in masks.items():
        result["opportunities"][name] = {
            k: opportunity(a[mask], sign(d[m+"_"+k][mask]), y[mask]) for k in ("multi2", "native")}
    for k, prob in weights.items():
        require(np.all((prob >= 0) & (prob <= 1)), "probability")
        result["ratings"][k] = dict(expected=float(prob@gain), n=int(round(prob.sum())),
                                    variable=int(((prob > 0) & (prob < 1)).sum()))
    hit = {k: v == y for k, v in choices.items()}
    for name in ("total", "outside", "lower", "hands", "direct", "single", "geometry"):
        mask = masks[name]
        ci = Interval(d["group"][mask])
        if name == "total":
            for k, v in hit.items():
                item = contrast(ci, v, old)
                item["change"] = int((choices[k] != a).sum())
                item["by_fold"] = [int(v[d["fold"] == j].sum())-int(old[d["fold"] == j].sum())
                                   for j in range(4)]
                require(item["change"] == item["fixed"]+item["harmed"], "cost")
                result["policies"][k] = item
            for k in ("primary", "weak", "single", "direct"):
                controls = [k+"_path_rank", k+"_fold_rank"]
                if k in ("single", "direct"):
                    controls.extend([k+"_native", k+"_agree_body", k+"_agree_native"])
                for other in controls:
                    result["paired"][k+"-vs-"+other] = contrast(ci, hit[k], hit[other])
        else:
            for k in ("full", "primary", "weak", "direct", "direct_native", "single",
                      "single_native", "all", "native", "half_rank", "half_random"):
                result.setdefault("strata", {}).setdefault(name, {})[k] = contrast(ci, hit[k][mask], old[mask])
    return result, hit


def score(runs, folder, key, out):
    meta = seal(folder, key)
    require(meta["code"] == signature() and meta["fit"] == PRIOR and meta["external"] == BLIND,
            "frozen input version")
    d = array(folder/"observations.npz")
    dec = {m: array(folder/(m+".npz")) for m in MODELS}
    prob = {m: array(folder/(m+"_ranks.npz")) for m in MODELS}
    for j, m in enumerate(MODELS):
        same(d["base"][:, j], dec[m]["full"])
        for v in dec[m].values():
            keep = d["kind"] == "original"
            same(v[keep], d["base"][keep, j])
    # First access to training targets after all action files and inputs are verified.
    rows, tags, folds, _ = plan(run(runs, "16_body"))
    same(folds[d["ids"]], d["fold"])
    same([rows[i]["sha"] for i in d["ids"]], d["sha"])
    ids = [tags[i]["id"] for i in d["ids"]]
    path = DATA/"train_gold.jsonl"
    require(digest(path) == load(DATA/"manifest.json")["outputs"][path.name], "answers")
    with path.open("rb") as f:
        target = decode(f, set(ids))
    y = np.array([target[i] for i in ids])
    same((d["base"] == y[:, None]).sum(0), [483, 488])
    masks = groups(d)
    report = dict(seal=key, seed=SEED, draws=REPS, groups=len(set(d["group"])), models={},
                  hico=hico(runs, array(folder/"external.npz")))
    hits = []
    for m in MODELS:
        result, hit = statistics(d, m, y, dec[m], prob[m], masks)
        report["models"][m] = result
        hits.append(hit)
        print(m, "changes", {k: v["net"] for k, v in result["policies"].items()})
    report["both_wrong"] = {k: int((~v & ~hits[1][k]).sum()) for k, v in hits[0].items()}
    report["common_repairs"] = {
        k: dict(fixed=int((v & hits[1][k] & ~hits[0]["full"] & ~hits[1]["full"]).sum()),
                harmed=int((~v & ~hits[1][k] & hits[0]["full"] & hits[1]["full"]).sum()))
        for k, v in hits[0].items()}
    with out.open("x") as stream:
        json.dump(report, stream, allow_nan=False, separators=(",", ":"), sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("runs", "folder", "key", "out"):
        cli.add_argument(k, type=str if k == "key" else Path)
    score(**vars(cli.parse_args()))
