"""Audit MQ120 using scalar option comparisons and archived output projections.

python -B scripts/mq120_audit.py MQ119 RUN RESULT_PIN D4 D8 T4 T8 CAP87 NEW_JSON
Rechecks votes and costs without reading row labels. Verifies fixed-quota effects
against MQ119 aggregates when the matched assignments are unique in every group.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq34_vlm import CLASSES
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq120_score import OLD_RESULTS, frozen

same = np.testing.assert_array_equal


def compare(z, side):
    """Compare A and B separately in original and reversed order."""
    def winner(a, b):
        return 0 if abs(a-b) <= 1e-12 else (1 if b > a else -1)
    (a, b), (c, d) = [v[:2] for v in z[:2]]
    first, second = winner(a, b), winner(c, d)
    letters = "".join({0: "?", 1: "B", -1: "A"}[v] for v in (first, second))
    gap = ((b-a)+(c-d))/2
    review = winner(0, gap)
    accept = (first == -side and second == side)
    return letters, review, accept, abs(gap)


def streams(paths, pins, versions):
    sources = {}
    same(list(CLASSES[:2]), ["A", "B"])
    for j, model in enumerate(MODELS):
        for g, folder in enumerate((paths[j], paths[j+2], paths[4]/model)):
            seal(folder, pins[model][g])
            cfg = load(folder/"config.json")
            require(cfg["key"] == model and cfg["revision"] == versions[model]
                    and cfg["ids"][:2] == [32, 33], "A/B token alignment")
            h, w = None, None
            if g < 2:
                h = np.load(folder/"states.npy", mmap_mode="r", allow_pickle=False)
                w = np.load(folder/"projection.npy", allow_pickle=False)
                require(h.shape[2] == w.shape[1] and len(w) == 10, "projection shape")
            sources[g, j] = read(folder/"scores.jsonl"), h, w
    return sources


def check_table(report, name, model, j, stats, k, n):
    """Closed-form recount for observed all-or-none groups."""
    merged = report[name]["models"][model]
    outcomes = report[name]["outcomes"]
    same([merged["proposals"], merged["accepted"]], [n, k])
    same(merged["vs_strength_mismatches"], 0)
    saved, missed = stats["stopped"]
    same([merged["avoided_harms"], merged["lost_gains"]], [saved, missed])
    for arm, score in stats["scores"].items():
        same(score, outcomes[arm]["correct"][j])
    for pair, (gain, harm) in stats["effects"].items():
        val = merged["paired"][pair]
        same([val["gain"], val["harm"], val["net"]], [gain, harm, gain-harm])
    gain, harm = stats["effects"]["U-S"]
    net = gain-harm
    dist = merged["random"]
    require(dist["counts"] == {str(net): "1"} and dist["assignments"] == "1"
            and dist["movable_groups"] == 0 and not dist["variable_result"]
            and dist["actual"] == dist["mean"] == dist["upper"] == net and dist["tail_ge"] == 1,
            "degenerate matched assignment")


def aggregate(panels, j):
    effects = {p: [0, 0] for p in ("U-S", "U-R", "M-S", "R-S", "U-M")}
    scores = dict.fromkeys("SRUM", 0)
    for old, accept_all in panels:
        change = old["paired"]["R-S"][MODELS[j]]
        g, h = change["gain"], change["harm"]
        for arm in scores:
            use_r = arm == "R" or (arm in "UM" and accept_all)
            scores[arm] += old["outcomes"]["R" if use_r else "S"]["correct"][j]
        for p, delta in (("R-S", (g, h)), ("U-S", (g, h) if accept_all else (0, 0)),
                         ("M-S", (g, h) if accept_all else (0, 0)),
                         ("U-R", (0, 0) if accept_all else (h, g))):
            for i in range(2):
                effects[p][i] += delta[i]
    return dict(scores=scores, stopped=effects["U-R"], effects=effects)


def main(last, run, pin, paths):
    result = load(run/"results.json", pin)
    old = load(last/"results.json", OLD_RESULTS)["panels"]
    d, rows = frozen(run/"blind", result["blind"], last)
    meta = load(run/"blind/seal.json")
    src = streams(paths[:-1], meta["observations"], meta["versions"])
    report = result["panels"]
    names = ("source", "transfer", "crossed")
    max_error, projs, checked = 0., 0, 0
    for j, model in enumerate(MODELS):
        bins = {}
        for g, panel in enumerate(names):
            letters = Counter()
            pool, accepted = {}, set()
            records, states, weights = src[g, j]
            for i, r in enumerate(rows):
                if r["panel"] != panel:
                    continue
                s = d["S"][i, j]
                if not r["review"]:
                    same([d[a][i, j] for a in "RUM"], [s]*3)
                    continue
                at = r["direct"] if g == 1 else r["i"]
                row = records[at]
                v = row["arms"]["D"] if g == 2 else row
                same(sum(v["tokens"][:2]), d["R_tokens"][i, j])
                z = v["scores"]
                pair, choice, use, strength = compare(z, s)
                letters[pair] += 1
                same(choice, d["R"][i, j])
                same(use, d["accept"][i, j])
                same(-s if use else s, d["U"][i, j])
                same([z[0][1]-z[0][0], z[1][0]-z[1][1]], d["margins"][i, j])
                if choice == -s:
                    pool[i] = (-strength, r["sha"])
                if use:
                    accepted.add(i)
                if states is not None:
                    scores = states[at, :2].astype(float) @ weights[:2].astype(float).T
                    target = np.array(z)[:2, :2]
                    max_error = max(max_error, float(abs(scores-target).max()))
                    require(compare(scores, s)[:3] == (pair, choice, use), "projection disagreement")
                    projs += 2
                checked += 2
            top = sorted(pool, key=pool.get)[:len(accepted)]
            same(sorted(top), np.flatnonzero(d["strong"][:, j] & (d["panel"] == panel)))
            require(set(top) == accepted and len(top) in (0, len(pool)), "nontrivial choice")
            bins[panel] = (len(top), len(pool))
            require(dict(letters) == {k: n for k, n in report[panel]["models"][model]["letters"].items()
                                      if n}, "letter counts")
        for name in report:
            use = names if name == "all" else names[1:] if name == "outside" else [name]
            stats = aggregate([(old[p], bins[p][0] == bins[p][1]) for p in use], j)
            k, n = map(sum, zip(*(bins[p] for p in use)))
            check_table(report, name, model, j, stats, k, n)
    summary = dict(results=pin, code=digest(Path(__file__)), paired_effects=50, fixed_distributions=10,
                   ordered_prompts=checked, projected_prompts=projs, raw_scores_only=checked-projs,
                   max_abs_logit_difference=max_error, reprojected_vote_mismatches=0,
                   evidence_verified=False)
    dump(paths[-1], summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("last", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("pin")
    parser.add_argument("paths", nargs=6, type=Path)
    main(**vars(parser.parse_args()))
