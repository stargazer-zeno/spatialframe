"""Build MQ126 detector-only proposals, B votes and two call lists.

python -B scripts/mq126_routes.py MQ109 MQ125 NEW
Only the sealed MQ109 choices and MQ125 pre-mask routes are read.
"""
import argparse
from pathlib import Path

from mq8_data import digest, dump
from mq23_join import iou
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_geometry import dilation
from mq109_select import select
from mq125_inputs import PIN, LIMIT, preflight, cap

PLAN = Path(__file__).resolve().parents[1]/"reports/mq126_pool/protocol.md"
PRIOR = "c906b128536e015673d63f0253eacb5efa18c9766f2f81b3a1b35625305f2235"
BASE = ("PT", "U")
MODES = ("PT", "K", "U", "W5", "W")


def consensus(index):
    return index["N"] if index["N"] == index["O"] == index["G"] else index["P"]


def weights(boxes, features):
    return [sum(iou(b, c)*f["P"] for c, f in zip(boxes, features, strict=True)) for b in boxes]


def route(raw, old, kernel):
    require(all(raw[k] == old[k] for k in ("sha", "regions", "boxes")), "binding")
    boxes = raw["boxes"]
    hands = raw["regions"]["local"]
    chosen, features = select(boxes, raw["scores"], hands, kernel)
    require(features == raw["features"] and chosen == raw["selected"], "ranking")
    rules = [preflight(b, hands, kernel) for b in boxes]
    empty = dict(B=0, ask=False, margin=None)
    for k, j in chosen.items():
        require(old["plans"][k] == dict(empty if j is None else rules[j], rank=j,
                cap=old["plans"][k]["cap"]), "preflight")
    targets = dict(PT=chosen["P"], U=consensus(chosen))
    plans = {k: dict(empty if j is None else rules[j], rank=j) for k, j in targets.items()}
    selected = sorted({j for j in chosen.values() if j is not None})
    return dict(sha=raw["sha"], boxes=boxes, regions=raw["regions"], plans=plans, selected=selected,
                B=[r["B"] for r in rules], support=weights(boxes, features) if hands else [])


def schedule(rows, key):
    plans = [r["plans"][key] for r in rows]
    allowed = cap(plans, LIMIT)
    for p, use in zip(plans, allowed, strict=True):
        p["cap"] = use
    return dict(asked=sum(p["ask"] for p in plans), charged=sum(allowed))


def main(source, prior, out):
    import cv2
    cv2.setNumThreads(1)
    seal(source/"selection", PIN)
    require(seal(prior/"selected", PRIOR)["selection"] == PIN, "source")
    raw = load(source/"selection/choices.json")
    old = load(prior/"selected/routes.json")
    kernel = dilation()
    rows = [route(r, o, kernel) for r, o in zip(raw, old, strict=True)]
    calls = {k: schedule(rows, k) for k in BASE}
    require(all(r["plans"]["PT"] == o["plans"]["P"] for r, o in zip(rows, old, strict=True)), "PT drift")
    keys = {(r["sha"], tuple(b)) for r in rows for b in r["boxes"]}
    n = sum(len(r["boxes"]) for r in rows)
    known = sum(len(r["selected"]) for r in rows)
    require(len(keys) == n == 1710 and known == 992 and len(rows) == 764, "scope")
    stats = dict(frames=len(rows), candidates=n, selected=known, unobserved=n-known,
                 extra_frames=sum(len(r["boxes"]) > len(r["selected"]) for r in rows),
                 changes=sum(r["plans"]["PT"]["rank"] != r["plans"]["U"]["rank"] for r in rows),
                 calls=calls)
    out.mkdir()
    dump(out/"routes.json", rows)
    dump(out/"coverage.json", stats)
    dump(out/"seal.json", dict(source=PIN, prior=PRIOR, protocol=digest(PLAN), code=digest(Path(__file__)),
         files={k: digest(out/k) for k in ("routes.json", "coverage.json")}))
    print(stats, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=3, type=Path)
    main(*cli.parse_args().paths)
