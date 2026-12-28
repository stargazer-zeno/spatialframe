"""Independent MQ123 recount from raw landmarks, prior votes and matched quotas.

python -B scripts/mq123_audit.py MQ16 MQ8 MQ33 MQ121 MQ122 RUN RESULT_SHA NEW_JSON
Checks decisions, costs, corrections and joint distribution. Also measures how
many pre-existing single-side errors the fixed list captured, after scoring.
"""
from collections import Counter
from itertools import product
from math import comb
from pathlib import Path
import argparse

import numpy as np
from mq8_data import checked, digest, dump, read
from mq23_transfer import verify, PREDICTIONS
from mq30_data import plan
from mq61_score import array
from mq77_inputs import seal, load
from mq77_policy import require
from mq101_audit import answers
from mq105_prepare import SOURCES
from mq122_score import REF
from mq123_inputs import PARTS, SELECTED
from mq123_frozen import TABLE, NAMES

same = np.testing.assert_array_equal


def state(pts, size, part, side):
    """Use raw COCO indices of the side opposite to the selected side."""
    j = 0 if side == 1 else 1
    w, h = size
    if part == "leg":
        keys = [13+j, 15+j]
    elif part == "foot":
        keys = [17+3*j, 18+3*j, 19+3*j]
    else:
        keys = [9+j, *range(91+21*j, 112+21*j)]
    return any(pts[k][2] >= .5 and 0 <= pts[k][0] < w and 0 <= pts[k][1] < h for k in keys)


def source_masks(source, hand, lower, base, d):
    public, index, _, _ = plan(source)
    seal(lower/"data", SOURCES["lower"])
    legs = {r["sha"]: r for r in read(lower/"data/raw.jsonl")}
    verify(hand, {k: PREDICTIONS[k] for k in ("pose.seal.json", "inputs.seal.json")})
    poses = {r["id"]: r for r in checked(hand, "teacher.jsonl", "pose.seal.json")}
    seal(base/"selected", SELECTED)
    before = load(base/"selected/rows.json")
    use = np.zeros(len(before), bool)
    for n, r in enumerate(before):
        i = r["i"]
        require(i == d["ids"][n] and r["sha"] == public[i]["sha"], "order")
        if r["kind"] != "single":
            continue
        if r["part"] == "hand":
            record = poses[index[i]["id"]]
            pts, size = record["joints"], record["size"]
        else:
            raw = legs[r["sha"]]
            pts, size = raw["joints"][0], raw["boxes"][0][2:]
        use[n] = state(pts, size, r["part"], r["vote"])
    return use


def combine(a, b):
    result = Counter()
    for ((x, y), n), ((u, v), m) in product(a.items(), b.items()):
        result[x+u, y+v] += n*m
    return result


def grouped(pairs, keep):
    """Enumerate counts per distinct outcome pair instead of adding individual rows."""
    freq = Counter(pairs)
    total = sum(freq.values())
    require(0 <= keep <= total, "allocation")
    def count(items, left):
        if not items:
            return Counter({(0, 0): 1}) if left == 0 else Counter()
        (x, y), n = items[-1]
        answer = Counter()
        start = max(0, left-sum(m for _, m in items[:-1]))
        for take in range(start, min(n, left)+1):
            ways = comb(n, take)
            for (a, b), m in count(items[:-1], left-take).items():
                answer[a+take*x, b+take*y] += ways*m
        return answer
    mass = count(list(freq.items()), keep)
    require(sum(mass.values()) == comb(total, keep), "combinations")
    return mass


def exact(labels, picks, singles, parts, s, alt, results):
    start, end = s == labels[:, None], alt == labels[:, None]
    movement = end.sum(1)-start.sum(1)
    rescue = end.any(1).astype(int)-start.any(1)
    metrics = list((end.astype(int)-start.astype(int)).T)+[rescue]
    all_events = [(movement, rescue), *((v, np.zeros(len(v), int)) for v in metrics),
                  (~start.any(1), np.zeros(len(labels), int))]
    distributions = []
    for x, y in all_events:
        mass = Counter({(0, 0): 1})
        for part in PARTS:
            idx = np.flatnonzero(singles & (parts == part))
            quota = int(picks[idx].sum())
            mass = combine(mass, grouped([(int(x[i]), int(y[i])) for i in idx], quota))
        distributions.append(mass)
    joint = distributions[0]
    total = sum(joint.values())
    def fraction(cond):
        return round(sum(m for (x, y), m in joint.items() if cond(x, y))/total, 9)
    a, b = int(movement[picks].sum()), int(rescue[picks].sum())
    actual = dict(assignments=str(total), actual=[a, b],
                  mean=[round(sum(k[i]*m for k, m in joint.items())/total, 6) for i in (0, 1)],
                  tail_sum=fraction(lambda x, y: x >= a),
                  tail_both=fraction(lambda x, y: x >= a and y >= b),
                  strictly_better_both=fraction(lambda x, y: x > a and y > b),
                  maintain_sum_reduce_failures=fraction(lambda x, y: x >= 0 and y > 0))
    require(results["joint"] == actual, "joint check")
    for k, mass in zip(NAMES+("fewer_failed",), distributions[1:-1], strict=True):
        require(results["marginal"][k]["counts"] == {str(x): str(m) for (x, _), m in mass.items()},
                "marginal check")
    error = distributions[-1]
    caught = int(sum(~start[picks].any(1)))
    return dict(eligible_errors=int(sum(~start[singles].any(1))), captured=caught,
                expected=round(sum(x*m for (x, _), m in error.items())/total, 6),
                tail_ge=round(sum(m for (x, _), m in error.items() if x >= caught)/total, 8))


def main(source, hand, lower, prior, base, run, pin, out):
    result = load(run/"results.json", pin)
    seal(prior/"blind", REF)
    ref = array(prior/"blind/decisions.npz")
    singles = ref["side"] != 0
    picks = source_masks(source, hand, lower, base, ref)
    seal(run/"selected", result["selected"])
    states = array(run/"selected/masks.npz")["state"]
    same(picks, ~np.isin(states, ["excluded", "none"]))
    same(singles, states != "excluded")
    masks = dict(S=np.zeros(len(picks), bool), P=picks, D85=singles)
    data = load(base/"tokenwork/table.json", TABLE)
    lengths = {r["sha"]: r["costs"] for r in data["rows"]}
    predictions = {}
    for arm, use in masks.items():
        root = base if arm == "S" else run/arm
        seal(root/"blind", result["pins"][arm])
        saved = array(root/"blind/decisions.npz")
        pred = np.where(use[:, None], ref["D_vote"], ref["KV_vote"])
        same(pred, saved["values"])
        predictions[arm] = pred
        counts = [0, 0, int(np.where(use, ref["D_cost"],
                  ref["KV_cost"]*((ref["rule"] == 0) & (ref["depth"] == 0))).sum())]
        inputs = 0
        for i, sha in enumerate(ref["sha"]):
            if ref["rule"][i] or ref["depth"][i] or (singles[i] and not use[i]):
                continue
            kind = "original" if ref["h"][i] else "restored" if ref["recover"][i] and not use[i] else "direct"
            for j, k in enumerate(NAMES[:2]):
                counts[j] += sum(lengths[sha][kind][k])
            inputs += 2
        require(counts == result["budget"][arm]["tokens"] and
                inputs == result["budget"][arm]["inputs"], "token totals")
    y, _ = answers(source, ref["ids"])
    capture = exact(y, picks, singles, ref["part"], predictions["S"], predictions["D85"], result["control"])
    scopes = dict(all=np.ones(len(picks), bool), single=singles, partial=picks, none=singles & ~picks)
    for part in PARTS:
        area = ref["part"] == part
        for group, suffix in (("single", ""), ("partial", "_partial"), ("none", "_none")):
            scopes[part+suffix] = scopes[group] & area
    comparisons = 0
    for name, mask in scopes.items():
        info = result["panels"][name]
        require(info["n"] == int(mask.sum()) and info["groups"] == len(set(ref["group"][mask])), "scope")
        for pair, row in info["changes"].items():
            a, b = [predictions[k][mask] == y[mask, None] for k in pair.split("-")]
            for j, model in enumerate(row["models"]):
                require(model["gain"] == sum(a[:, j] & ~b[:, j]) and
                        model["harm"] == sum(~a[:, j] & b[:, j]), "paired")
            require(row["shared"]["new"] == sum(b.any(1) & ~a.any(1)) and
                    row["shared"]["rescued"] == sum(a.any(1) & ~b.any(1)), "simultaneous")
            comparisons += 1
    dump(out, dict(results=pin, paired_panels=comparisons, votes=sum(x.size for x in predictions.values()),
                   distributions=5, partial=int(picks.sum()), cost_ledgers=len(masks),
                   post_score_error_capture=capture))
    print(load(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "hand", "lower", "prior", "base", "run", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(cli.parse_args()))
