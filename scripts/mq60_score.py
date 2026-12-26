"""Evaluate MQ60 on the entire sample after BOTH blinded replays pass."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, POSE_SHA
from mq16_fit import require, load
from mq23_transfer import verify
from mq38_source import condition
from mq57_score import bootstrap
from mq58_score import predict, match
from mq59_score import unary
from mq60_capture import replay, views
from mq60_panel import PROTOCOL
import mq60_pose
import mq60_panel

METHODS = ("D", "R", "W", "A", "B")
GAPS = ("W-D", "W-R", "W-A", "W-B", "R-D", "A-D")
SEAL = "4007908fd8d882eaaecd04ae3f7a9b7afd59f3908b5ae6733fa8a99589c8a703"


def bind(root):
    geo = root/"pose"
    meta = load(geo/"seal.json")
    require(meta["weight"] == POSE_SHA and meta["protocol"] == digest(PROTOCOL) and
            meta["code"] == digest(Path(mq60_pose.__file__)) and
            meta["source"] == digest(root/"blind/seal.json"), "pose")
    verify(geo, meta["files"])
    data = mq60_pose.views(root/"blind")
    panel = load(root/"panel/rows.json")
    jobs, routes = [], []
    for i, (r, p, src) in enumerate(zip(data, load(geo/"joints.json"), panel, strict=True)):
        require(i == p["i"] and p["sha"] == r["sha"] and not p["evidence_verified"] and
                all(r[k] == src[k] for k in ("sha", "name", "person", "size")), "pose order")
        routes.append(mq60_pose.route(r, i, p["joints"][9:11], jobs))
    require(jobs == views(geo/"jobs.json") and routes == load(geo/"map.json"), "route replay")
    return data, jobs, routes


def policies(route, direct, action):
    ref = route["action"]
    n, best = route["count"], route["best"]
    w = direct if ref is None else (action ^ ref[1] if action >= 0 else -1)
    r = w if n == 2 else direct
    return dict(D=direct, W=w, R=r, A=best if n == 1 else r, B=direct if best is None else best)


def row(r, route, y, scores, jobs):
    require(y["sha"] == r["sha"] and y["side"] in (0, 1) and
            condition(y["points"], r["size"]) == y["wrist"], "label identity")
    ref, n, best = route["action"], route["count"], route["best"]
    direct = unary(scores[route["direct"]])
    act = None if ref is None else predict(scores[ref[0]])
    pred = policies(route, direct, act)
    diagnostic = None
    if ref and y["wrist"] == "both":
        j, left = ref
        # Truth is in anatomical order, so the permutation maps point to body side.
        swap, ok = match(jobs[j]["points"], y["points"])
        diagnostic = dict(unique=swap >= 0, located=ok, identity=swap == left,
                          action=swap >= 0 and act >= 0 and act ^ swap == y["side"],
                          cancelled=swap >= 0 and swap != left and pred["W"] == y["side"])
    return dict(name=r["name"], n=n, wrist=y["wrist"], y=y["side"], used=ref is not None,
                pred=pred, cost=dict(D=2, W=2, R=2, A=0 if n == 1 else 2,
                                    B=2 if best is None else 0), check=diagnostic)


def tally(rows):
    return dict(n=len(rows), correct={k: sum(r["pred"][k] == r["y"] for r in rows) for k in METHODS})


def grouped(rows):
    checks = [r["check"] for r in rows if r["check"] is not None]
    return dict(**tally(rows), actions=sum(r["used"] for r in rows),
                inputs={k: sum(r["cost"][k] for r in rows) for k in METHODS},
                missing={k: sum(r["pred"][k] < 0 for r in rows) for k in METHODS},
                eligible=len(checks), checks={k: sum(d[k] for d in checks) for k in
                ("unique", "located", "identity", "action", "cancelled")})


def paired(rows, key):
    if not rows:
        return None
    a, b = key.split("-")
    v = [int(r["pred"][a] == r["y"])-int(r["pred"][b] == r["y"]) for r in rows]
    return bootstrap(v, np.ones(len(v), bool), [r["name"] for r in rows])


def summary(rows):
    counts = {s: [r for r in rows if r["n"] == s] for s in range(3)}
    names = {s: tally([r for r in rows if r["name"] == s]) for s in sorted({r["name"] for r in rows})}
    macro = {k: float(np.mean([t["correct"][k]/t["n"] for t in names.values()])) for k in METHODS}
    return dict(all=grouped(rows), reliability={str(s): grouped(z) for s, z in counts.items()},
                annotation={s: tally([r for r in rows if r["wrist"] == s]) for s in
                            ("both", "close", "left", "right", "none")},
                side={k: tally([r for r in rows if r["y"] == i]) for i, k in enumerate(("left", "right"))},
                nouns=names, macro=macro,
                gaps={k: dict(all=paired(rows, k), single=paired(counts[1], k)) for k in GAPS})


def gate(models):
    return all(models[m]["gaps"][k]["all"]["ci"][0] > 0
               for m in ("q4", "q8") for k in ("W-D", "W-R", "W-A"))


def run(root, archive, q4, q8, out):
    pixels = load(root/"pixels.json")
    require(pixels["pixel_matches"] == 0, "MirrorQA overlap")
    data, jobs, routes = bind(root)
    folders = {"q4": q4, "q8": q8}
    captures = {m: replay(f, root/"pose/jobs.json", archive, m) for m, f in folders.items()}
    panel = root/"panel"
    require(digest(panel/"seal.json") == SEAL, "panel seal")
    seal = load(panel/"seal.json")
    verify(panel, seal["files"])
    require(seal["code"] == digest(Path(mq60_panel.__file__)) and
            seal["protocol"] == digest(PROTOCOL), "selection")
    truth = load(panel/"truth.json")
    results, private = {}, {}
    for m, scores in captures.items():
        rows = [row(r, route, y, scores, jobs) for r, route, y in zip(data, routes, truth, strict=True)]
        private[m] = rows
        results[m] = summary(rows)
        print(m, results[m]["all"])
    out.mkdir()
    dump(out/"records.json", private)
    dump(out/"results.json", dict(models=results, passes=gate(results), mirror=pixels,
                                  coverage=load(panel/"coverage.json"), pose=load(root/"pose/coverage.json")))
    dump(out/"seal.json", dict(panel=SEAL, code=digest(Path(__file__)),
        captures={k: digest(v/"seal.json") for k, v in folders.items()},
        files={k: digest(out/k) for k in ("results.json", "records.json")}))
    print("passes", gate(results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "q4", "q8", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
