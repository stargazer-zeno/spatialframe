"""Measure hand/object support and fit arm identity models from public train data.

Usage: python -B scripts/mq23_hands.py HAKE HALPE MQ16_PLAN NEW [--offset].
Writes a compact summary and local-only pose/interaction rows, with checksums.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

from mq8_data import digest, dump, checked
from mq22_contact import PLAN, distinct, overlap, argmin
from mq23_join import join, iou, PINS
from mq23_arms import crossfit, identity, SEED

REPORT = Path("reports/mq23_hands")


def mirror(plan):
    if json.loads((plan/"seal.json").read_bytes())["files"] != PLAN:
        raise ValueError("unexpected training plan")
    public, idx = [checked(plan, name, "seal.json") for name in PLAN]
    hand = {r["id"]: q for q, r in zip(public, idx) if r["part"] == "hand"}
    held = {k for k, q in hand.items() if re.search(r"\b(hold|holds|held|holding)\b", q["question"], re.I)}
    assert len(public) == len(idx) == 1072 and len(hand) == 324 and len(held) == 239
    return hand, held


def support(items, questions):
    cells = defaultdict(lambda: [set() for _ in range(4)])
    counts = [0]*4
    grouped = defaultdict(list)
    for t in items:
        p, side = t["pose"], t["side"]
        cell = 2*side + (side ^ p["left"])
        counts[cell] += 1
        cells[t["name"]][cell].add(p["photo"])
        grouped[p["person"]].append(t)
    dual = [g for g in grouped.values()
            if len(g) == 2 and len({x["name"] for x in g}) == len({x["side"] for x in g}) == 2
            and not iou(g[0]["obj"], g[1]["obj"])]
    complete = [n for n, v in cells.items() if distinct(v)]

    def vocabulary(names):
        return {tuple(re.findall(r"[a-z0-9]+", n.casefold())) for n in names}

    return dict(interactions=len(items), images=len({x["pose"]["photo"] for x in items}),
                people=len(grouped), cells=counts, nouns=len(cells), four_photos=len(complete),
                dual_people=len(dual), dual_images=len({g[0]["pose"]["photo"] for g in dual}),
                dual_pairs=len({tuple(sorted(t["name"] for t in g)) for g in dual}),
                any_match=overlap(questions, vocabulary(cells)),
                complete_match=overlap(questions, vocabulary(complete)),
                dual_match=overlap(questions, vocabulary(t["name"] for g in dual for t in g)))


def locate(points, box):
    a, b, u, v = box
    center = ((a+u)/2, (b+v)/2)
    return dict(center=argmin(*(math.dist(pt, center) for pt in points)),
                rectangle=argmin(*(math.hypot(max(a-x, x-u, 0), max(b-y, y-v, 0))
                                   for x, y in points)))


def measure(items):
    out = {}
    for key in ("center", "rectangle"):
        stats = Counter(n=len(items), located=0, ties=0)
        methods = defaultdict(lambda: Counter(identity=0, both=0, cancelled=0, answer=0))
        for t in items:
            p, side = t["pose"], t["side"]
            pos = locate(p["points"], t["obj"])[key]
            good = pos == (side ^ p["left"])
            stats["located"] += good
            stats["ties"] += pos is None
            for name, pred in p.get("pred", {}).items():
                c = methods[name]
                ok = pred == p["left"]
                c["identity"] += ok
                c["both"] += good and ok
                c["cancelled"] += pos is not None and not good and not ok
                c["answer"] += pos is not None and (pos ^ pred) == side
        assert all(c["answer"] == c["both"] + c["cancelled"] for c in methods.values())
        out[key] = dict(**stats, methods=dict(methods))
    return out


def code():
    files = [Path(__file__).with_name(n+".py") for n in
             ("mq23_hands", "mq23_join", "mq23_arms", "mq22_contact", "mq8_data")]
    files += [REPORT/n for n in ("protocol.md", "boxes.md")]
    return {f.name: digest(f) for f in files}


def run(hake, halpe, plan, new, offset):
    if not __debug__:
        raise RuntimeError("run without -O")
    new.mkdir(parents=True, exist_ok=False)
    hand, _ = mirror(plan)
    questions = [r["question"] for r in hand.values()]
    poses, items, flow = join(hake, halpe, int(offset))
    good, splits, b = crossfit(poses)
    selected = [t for t in items if t["pose"]["feat"] is not None]
    users = {t["pose"]["person"]: t["pose"] for t in selected}
    summary = dict(seed=SEED, offset=int(offset), code=code(), inputs=PINS,
                   plan=PLAN, flow=flow, poses=len(poses),
                   two_wrists=sum(p["points"] is not None for p in poses),
                   support=support(items, questions), complete=support(selected, questions),
                   identity=identity(good), matched_identity=identity(list(users.values())),
                   all_location=measure([dict(t, pose={k: t["pose"][k] for k in ("points", "left")})
                                         for t in items]),
                   joint=measure(selected), folds=splits, coefficients=b)
    dump(new/"summary.json", summary)
    with (new/"people.jsonl").open("x") as f:
        for p in poses:
            print(json.dumps(p, default=lambda a: a.tolist(), allow_nan=False), file=f)
    with (new/"links.jsonl").open("x") as f:
        for t in items:
            print(json.dumps(dict(t, pose=t["pose"]["person"])), file=f)
    dump(new/"seal.json", dict(files={k: digest(new/k) for k in
                                      ("summary.json", "people.jsonl", "links.jsonl")}))
    print(new, flow, "complete", len(good), "matched", len(selected), "dual", summary["support"]["dual_people"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("hake", "halpe", "plan", "new"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--offset", action="store_true")
    run(**vars(cli.parse_args()))
