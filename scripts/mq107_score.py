"""Score sealed MQ107 hands against individual contact identity and screen order.

python -B scripts/mq107_score.py RUN GIVEN_PIN AUTO_PIN MQ106 MQ88 MQ89 MQ105 NEW_JSON
Ground truth and detection matching occur only here. No selection is revised.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import digest, dump
from mq23_join import iou
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_extract import recover
from mq89_geometry import HUMAN
from mq89_stats import compare, answers
from mq106_inputs import REGISTRY, PAIR, SEED
from mq106_score import OBS
import mq107_detect as det
import mq107_read as reader

CONTRASTS = ("SB", "SD", "SR", "RB", "CR", "VC", "SV", "VB")


def match(boxes, hands):
    """Map predictions to reference indices after sealing. Tied or missing assignments fail."""
    if not boxes:
        return [0, 0], 0
    require(len(boxes) == len(hands) == 2, "two candidate slots")
    (a, b), (c, d) = [[iou(p, h) for h in hands] for p in boxes]
    chosen = [(-1 if x > y else 1) if x != y and max(x, y) >= .5 else 0
              for x, y in ((a, b), (c, d))]
    if a+d > b+c and min(a, d) >= .5:
        return chosen, 1
    if b+c > a+d and min(b, c) >= .5:
        return chosen, -1
    return chosen, 0


def convert(votes, mapping):
    return {k: mapping[0] if v == -1 else mapping[1] if v == 1 else 0 for k, v in votes.items()}


def frozen(run, mode, pin):
    root = run/mode
    meta = seal(root, pin)
    require(meta["plan"] == digest(det.PLAN) and meta["mode"] == mode and
            meta["inputs"] == det.INPUT and meta["masks"] == reader.RAW and
            meta["code"] == digest(Path(reader.__file__)), "stale outputs")
    return load(root/"votes.json"), meta["capture"]


def outcomes(rows, pred, groups, main):
    both = compare(rows, pred, groups, CONTRASTS if main else ("SB", "SV"), boot=True)
    individual = compare(rows, pred, [(q,) for g in groups for q in g],
                         ("SB", "CR", "VC", "SV") if main else ("SB",), boot=True)
    return dict(pairs=both, queries=individual)


def score(run, given_pin, auto_pin, mq106, mq88, mq89, mq105, out):
    given, _ = frozen(run, "given", given_pin)
    auto, capture = frozen(run, "auto", auto_pin)
    meta = load(mq106/"visor/seal.json", det.INPUT)
    links = load(mq106/"visor/join.json", meta["files"]["join.json"])
    prompts = load(mq106/"visor/prompts.json", meta["files"]["prompts.json"])
    rows = load(mq88/"data/rows.json", REGISTRY)
    groups = [tuple(map(tuple, g)) for g in load(mq105/"contact/pairs.json", PAIR)]
    require(digest(mq89/"data/seal.json") == OBS, "previous boxes")
    old = recover(mq89/"data")
    require(len(groups) == 397 and len({q for g in groups for q in g}) == 794, "pairs")
    pred = {k: {} for k in ("given", "selected", "strict", "screen", "fallback")}
    available, double, present = set(), set(), set()
    freq, stats, failures, parts = Counter(), Counter(), Counter(), Counter()
    for g, a, r, photo in zip(given, auto, links, prompts, strict=True):
        i, j = q = (r["i"], r["j"])
        require(g["sha"] == a["sha"] == photo["sha"] and q not in present and g["hands"] == r["hands"]
                and g["parts"] == a["parts"], "bad join")
        present.add(q)
        y = rows[i]["gold"][j]
        require(y in (-1, 1), "truth must be observed")
        slots, identity = match(a["hands"], r["hands"])
        freq[a["count"]] += 1
        stats[a["status"]] += 1
        parts["single" if g["parts"] == 1 else "multiple"] += 1
        if a["hands"]:
            available.add(q)
        if identity:
            double.add(q)
            stats["swapped" if identity == -1 else "ordered"] += 1
        pred["given"][q] = g["votes"]
        pred["screen"][q] = a["votes"]
        pred["selected"][q] = convert(a["votes"], slots)
        pred["strict"][q] = {k: v*identity for k, v in a["votes"].items()}
        if not a["hands"]:
            reason = "unavailable"
        elif y not in slots:
            reason = "no_matching_target"
        elif not a["votes"]["S"]:
            reason = "unresolved"
        elif pred["selected"][q]["S"] == y:
            reason = "correct"
        else:
            reason = "wrong_choice"
        failures[reason] += 1
    def included(pool):
        return [g for g in groups if all(q in pool for q in g)]
    complete = included(present)
    require(len(present) == 764 and len(complete) == 382 and
            sum(freq.values()) == 764, "coverage")
    for group in groups:
        use = all(q in available for q in group)
        for i, j in group:
            q = (i, j)
            previous = answers(old[i][j], HUMAN)["B"]
            base = dict.fromkeys(reader.ARMS, previous)
            if q not in present:
                pred["given"][q] = base
                for arm in ("screen", "strict", "selected"):
                    pred[arm][q] = dict.fromkeys(reader.ARMS, 0)
            pred["fallback"][q] = pred["screen"][q] if use else base
    metrics = {k: outcomes(rows, v, groups, k in ("given", "selected")) for k, v in pred.items()}
    for key in ("given", "selected"):
        metrics[key+"_complete"] = outcomes(rows, pred[key], complete, False)
    for k, pool in (("available", available), ("matched", double)):
        if len(included(pool)) > 0:
            metrics[k+"_pairs"] = compare(rows, pred["selected"], included(pool), CONTRASTS)
    hits = metrics["given"]["pairs"]["hits"]
    require([hits[k] for k in "BRVS"] == [144, 141, 189, 190] and
            failures["correct"] == metrics["selected"]["queries"]["hits"]["S"], "historical reconciliation")
    dif = metrics["selected"]["pairs"]["changes"]
    coverage = dict(images=len(present), histogram=dict(freq), detection=dict(stats),
                    components=dict(parts), paired_frames=len(available), matched_frames=len(double),
                    available_pairs=len(included(available)), matched_pairs=len(included(double)),
                    complete_pairs=len(complete), selected_errors=dict(failures))
    data = dict(metrics=metrics, coverage=coverage, capture=capture, seed=SEED, plan=digest(det.PLAN),
                given=given_pin, auto=auto_pin, code=digest(Path(__file__)),
                continue_shape=dif["S-B"]["net"] > 0, beats_hull=dif["S-V"]["net"] > 0)
    dump(out, data)
    print(out.resolve(), "coverage", coverage)
    for k, v in metrics.items():
        if "queries" in v:
            print(k, v["pairs"]["n"], v["pairs"]["hits"], v["queries"]["hits"])
    print("S-B", dif["S-B"], "S-V", dif["S-V"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("given_pin")
    parser.add_argument("auto_pin")
    parser.add_argument("paths", type=Path, nargs=5)
    args = parser.parse_args()
    score(args.run, args.given_pin, args.auto_pin, *args.paths)
