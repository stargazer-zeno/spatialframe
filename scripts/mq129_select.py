"""MQ129 pre-score tool review selection on the historical MirrorQA training panel.

python -B scripts/mq129_select.py MQ16 MQ8 MQ33 MQ79 MQ122 MQ124 NEW
Emit private requests for mq122_pack and public coverage counts, without model scores.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import checked, digest, dump, read
from mq23_transfer import verify, PREDICTIONS
from mq30_data import plan
from mq61_score import array
from mq66_predict import strength
from mq72_agent import CUT, FIELDS, RULES, execute
from mq77_inputs import load, seal
from mq77_policy import require
from mq79_axis import distance, stable
from mq79_prepare import parse as axis
from mq105_prepare import SOURCES
from mq122_inputs import MAPS, PHOTOS, coverage
import mq122_policy as policy
from mq123_inputs import SELECTED
from mq124_replay import schedule

PLAN = Path(__file__).resolve().parents[1]/"reports/mq129_review/protocol.md"
MEASURES = "33be5943bd38d0c0d185efc55fdcff436440ace7d94e1367a54404cd7262a9dc"
same = np.testing.assert_array_equal


def hands(pts, size):
    def q(j):
        x, y, v = pts[j]
        return v if 0 <= x < size[0] and 0 <= y < size[1] else -1
    return np.array([max(q(9+s), sorted(q(j+21*s) for j in range(91, 112))[-5])
                     for s in (0, 1)])


def risk(row, obs, pts, size, question, xy, maps):
    """Larger is riskier. Scores are comparable only within a tool route."""
    k, p, code, vote = (row[x] for x in ("kind", "part", "code", "vote"))
    if k == "geometry":
        require(execute(code, obs, strict=True) == vote != 0, "side mapping")
        field = RULES[code][0]
        a, b = obs[:, FIELDS.index(field)]
        return 1 - abs(b-a)/CUT.get(field, .035)
    if k == "depth":
        a, b = distance(maps(), xy)
        require(a*b > 0 and int(stable(a, b))*axis(question)[1]*row["h"] == vote, "depth")
        return abs(a-b)/(abs(a)+abs(b))
    require(k == "single" and policy.only_side(pts, size, p) == vote != 0, "visibility")
    conf = hands(pts, size) if p == "hand" else strength(pts, size, p)
    same(conf >= .5, [vote == -1, vote == 1])
    return -max(conf)


def rank(kind, scores):
    active = np.isin(kind, policy.FREE)
    same(np.isfinite(scores), active)
    chosen = np.zeros(len(kind), bool)
    edges = {}
    for k in policy.FREE:
        ix = np.flatnonzero(kind == k)
        order = ix[np.argsort(-scores[ix], kind="stable")]
        count = (len(order)+2)//5
        chosen[order[:count]] = True
        if count:
            eq = scores[ix] == scores[order[count-1]]
            edges[k] = dict(tied=int(eq.sum()), used=int(chosen[ix][eq].sum()))
    return chosen, edges


def baseline(base, prior):
    seal(prior/"selected", MEASURES)
    d = array(prior/"selected/measures.npz")
    seal(base/"selected", SELECTED)
    rows = load(base/"selected/rows.json")
    for key in ("i", "sha", "part", "code", "h"):
        same([r[key] for r in rows], d["ids" if key == "i" else key])
    return d, [schedule(r, int(v)) for r, v in zip(rows, d["M"], strict=True)]


def redirect(r, xy):
    require(r["kind"] in policy.FREE and bool(xy) == bool(r["h"]), "review support")
    return dict(r, kind="original" if xy else "direct", xy=xy, vote=0, order=r["h"] or 1)


def main(source, hand, lower, depth, base, prior, out):
    d, rows = baseline(base, prior)
    public, idx, _, parts = plan(source)
    same(parts[d["ids"]], d["part"])
    verify(hand, {k: PREDICTIONS[k] for k in ("pose.seal.json", "inputs.seal.json")})
    names = {r["id"]: r["sha"] for r in checked(hand, "public.jsonl", "inputs.seal.json")}
    poses = {r["id"]: r for r in checked(hand, "teacher.jsonl", "pose.seal.json")}
    seal(lower/"data", SOURCES["lower"])
    legs = {r["sha"]: r for r in read(lower/"data/raw.jsonl")}
    seal(depth/"data", PHOTOS)
    frames = load(depth/"data/images.json")
    loc = {r["sha"]: j for j, r in enumerate(frames)}
    cap = Path((depth/"capture.path").read_text().strip())
    manifest = load(cap/"seal.json", MAPS)["files"]
    kind = np.array([r["kind"] for r in rows])
    scores = np.full(len(rows), np.nan)
    all_rows = list(rows)
    active = np.isin(kind, policy.FREE)
    for n in np.flatnonzero(active):
        row = rows[n]
        i, sha, p = row["i"], row["sha"], row["part"]
        require(public[i]["sha"] == sha, "image")
        if p == "hand":
            key = idx[i]["id"]
            require(names[key] == sha, "hand")
            pts, size = poses[key]["joints"], poses[key]["size"]
        else:
            raw = legs[sha]
            require(raw["boxes"][0][:2] == [0, 0], "full frame")
            pts, size = raw["joints"][0], raw["boxes"][0][2:]

        def maps():
            j = loc[sha]
            name = f"maps/{j}.npy"
            require(frames[j]["size"] == size and digest(cap/name) == manifest[name], "map")
            return np.load(cap/name, allow_pickle=False)

        xy = policy.centers(pts, size, p)
        all_rows[n] = redirect(row, xy)
        scores[n] = risk(row, d["obs"][n], pts, size, public[i]["question"], xy, maps)
    chosen, edges = rank(kind, scores)
    same([sum(chosen & (kind == k)) for k in policy.FREE], [30, 13, 17])
    out.mkdir()
    np.savez(out/"selection.npz", kind=kind, scores=scores, chosen=chosen, active=active,
             **{k: d[k] for k in ("ids", "part", "group", "h")})

    def counts(mask):
        return dict(n=int(mask.sum()), chosen=int(sum(mask & chosen)),
                    dual=int(sum(mask & (d["h"] != 0))),
                    chosen_dual=int(sum(mask & chosen & (d["h"] != 0))))

    info = dict(M=coverage(rows), eligible=counts(active), boundary=edges,
                routes={k: {p: counts((kind == k) & ((d["part"] == p) if p != "all" else active))
                            for p in ("all", "hand", "foot", "leg")} for k in policy.FREE})
    require(info["M"]["inputs"] == 624 and info["eligible"]["dual"] == 212, "base")
    dump(out/"coverage.json", info)
    for arm, mask in (("U", chosen), ("All", active)):
        folder = out/arm
        folder.mkdir()
        requests = [all_rows[j] if take else rows[j] for j, take in enumerate(mask)]
        dump(folder/"rows.json", requests)
        dump(folder/"seal.json", dict(policy=digest(Path(policy.__file__)),
             files={"rows.json": digest(folder/"rows.json")}))
    dump(out/"seal.json", dict(plan=digest(PLAN), code=digest(Path(__file__)),
         files={str(f.relative_to(out)): digest(f) for f in sorted(out.rglob("*")) if f.is_file()}))
    print(info, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=7, type=Path)
    main(*cli.parse_args().paths)
