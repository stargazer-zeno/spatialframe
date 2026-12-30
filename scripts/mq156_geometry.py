"""Freeze geometry for MQ156 from the existing two independently ordered box lists.

python -B scripts/mq156_geometry.py MQ154_PAIRS NEW
Only the pinned given.json and its receipt are read. No target join or model call.
"""
import argparse
from pathlib import Path

from mq8_data import digest, dump
from mq23_join import valid
from mq32_subject import center
from mq77_inputs import load
from mq77_policy import require
from mq154_assign import select
from mq154_images import PAIRS

SPEC = Path(__file__).resolve().parents[1]/"reports/mq156_support/protocol.md"
PLAN = "7e63bbc11945ced0bdb390ef9ef0f9df6b72e37f319e703faa78c9daefe14a5f"
RULES = ("horizontal", "nearest", "cover", "joint")


def geometry(people, objects, size):
    for boxes in (people, objects):
        require(len(boxes) == 2 and len(set(map(tuple, boxes))) == 2 and
                all(valid(b, *size) for b in boxes), "two distinct valid boxes")
    actions = select(people, objects)
    actors_flip = select(people[::-1], objects)
    objects_flip = select(people, objects[::-1])
    for name in RULES:
        require(actions[name] == actors_flip[name][::-1], "person permutation")
        require(actions[name] == tuple(None if j is None else 1-j for j in objects_flip[name]),
                "object permutation")
    return {k: actions[k] for k in RULES}


def relation(people, targets):
    def dx(boxes):
        return center(boxes[0])[0]-center(boxes[1])[0]
    product = dx(people)*dx(targets)
    return "tie" if product == 0 else "direct" if product > 0 else "reverse"


def outcome(indices, expected):
    if None in indices:
        return "abstain"
    if indices[0] == indices[1]:
        return "reuse"
    return "correct" if list(indices) == list(expected) else "swap"


def assess(people, objects, choices, targets):
    expected = [objects.index(t) for t in targets]
    require(sorted(expected) == [0, 1], "bijection")
    results = {k: outcome(choices[k], expected) for k in RULES}
    sign = relation(people, targets)
    require({"tie": "abstain", "direct": "correct", "reverse": "swap"}[sign]
            == results["horizontal"], "order parity")
    h, d = (choices[k] for k in RULES[:2])
    return dict(methods=results, order=sign, conflict=None not in [*h, *d] and list(h) != list(d),
                hard=all(results[k] != "correct" for k in RULES[:2]),
                missed_by_all="correct" not in results.values())


def run(pairs, out):
    require(digest(SPEC) == PLAN, "plan")
    meta = load(pairs/"seal.json", PAIRS)
    given = load(pairs/"given.json", meta["files"]["given.json"])
    require(len(given) == len({r["file"] for r in given}) == 170, "fixed photos")
    rows = []
    for view in given:
        require(view["people"] == sorted(view["people"]) and view["pool"] == sorted(view["pool"]),
                "independent ordering")
        rows.append(geometry(view["people"], view["pool"], view["size"]))
    out.mkdir()
    dump(out/"choices.json", rows)
    dump(out/"seal.json", dict(pairs=PAIRS, plan=PLAN, code=digest(Path(__file__)),
                               files={"choices.json": digest(out/"choices.json")}))
    print("sealed", len(rows), digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pairs", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
