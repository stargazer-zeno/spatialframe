"""MQ57 cross-model wrist assignment, pose mapping and paired noun contrasts.

python -B scripts/mq57_score.py PANEL BLIND POSE MQ24_INPUT MQ8 Q4_RUN Q8_RUN NEW
Both model archives are required before label access. Outputs aggregate results
and private per-row predictions, including failures and fallbacks.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, POSE_SHA, read
from mq16_fit import require, load
from mq24_data import load as bank_rows
from mq24_geometry import features
from mq57_capture import ARMS, replay, code
from mq57_fetch import read_panel
from mq57_panel import BANK, CELLS
from mq57_prepare import PANEL, views

TOL = 1e-12


def choose(x):
    require(math.isfinite(x), "nonfinite")
    return -1 if abs(x) <= TOL else int(x > 0)


def decisions(logits):
    z = np.asarray(logits, dtype=float)
    require(z.shape == (8, 10) and np.isfinite(z).all(), "logits")
    diff = np.logaddexp(z[:, 8], z[:, 9])-np.logaddexp(z[:, 6], z[:, 7])
    diff[:2] = z[:2, 1]-z[:2, 0]
    return {k: choose(d) for k, d in zip(ARMS, (diff[::2]-diff[1::2])/2, strict=True)}


def identity(wrists, points, size):
    w, h = size
    require(np.asarray(wrists).shape == (2, 3) and np.isfinite(wrists).all(), "two wrists")
    (a, b), (p, q) = [r[:2] for r in wrists], points
    s0 = math.dist(a, p)+math.dist(b, q)
    s1 = math.dist(a, q)+math.dist(b, p)
    reason = "ok"
    if min(r[2] for r in wrists) < .5:
        reason = "confidence"
    elif not all(0 <= x < w and 0 <= y < h for x, y, _ in wrists):
        reason = "bounds"
    elif abs(s0-s1) <= TOL:
        reason = "tie"
    good = reason == "ok"
    return dict(pose=choose(s0-s1) if good else -1, status=reason,
                screen=choose(a[0]-b[0]) if good else -1, conf=min(r[2] for r in wrists),
                error=min(s0, s1)/2/math.hypot(w, h), cost_gap=abs(s0-s1))


def bind(panel, blind, pose, bank):
    require(digest(panel/"rows.json") == PANEL and digest(bank/"seal.json") == BANK, "panel")
    meta = load(pose/"seal.json")
    require(meta["weight"] == POSE_SHA and meta["joints"] == digest(pose/"joints.json") and
            meta["source"] == digest(blind/"seal.json") and meta["code"] == load(blind/"seal.json")["code"],
            "pose version")
    rows = bank_rows(bank, "main")
    records = []
    for i, (r, b, j) in enumerate(zip(read_panel(panel), views(blind), load(pose/"joints.json"), strict=True)):
        x = rows[r["index"]]
        require(all(b[k] == r[k] for k in b if k != "image") and x["photo"] == Path(r["path"]).name
                and x["obj"] == b["obj"] and x["name"] == b["name"] and x["size"] == b["size"]
                and b["points"] == [a["wrist"] for a in x["arms"]] and j["sha"] == b["sha"]
                and j["i"] == i and not j["evidence_verified"], "row alignment")
        pos = features(x["arms"], x["obj"], x["scale"])[1]["mean_hand"]
        info = identity(j["joints"][9:11], b["points"], b["size"])
        records.append(dict(noun=x["name"], i=i, side=x["side"], target=x["target"],
                            left=x["target"] ^ x["side"], nearest=pos, **info))
    require(len({r["noun"] for r in records}) == 28 and all(
        [(x["target"], x["left"]) for x in records[k:k+4]] == list(CELLS) and
        len({x["noun"] for x in records[k:k+4]}) == 1 for k in range(0, len(records), 4)), "cells")
    return records


def bootstrap(values, subset, noun):
    v, use = np.asarray(values, float), np.asarray(subset)
    groups, keys = np.unique(noun, return_inverse=True)
    require(use.dtype == bool and v.shape == use.shape == keys.shape and use.any(), "bootstrap units")
    num = np.bincount(keys, v*use)
    den = np.bincount(keys, use.astype(float))
    draws = np.random.default_rng(20261226).integers(len(groups), size=(10000, len(groups)))
    n = den[draws].sum(1)
    sel = n > 0
    rates = num[draws].sum(1)[sel]/n[sel]
    return dict(n=int(den.sum()), groups=int((den > 0).sum()), draws=int(sel.sum()),
                positive=int((v[use] > 0).sum()), negative=int((v[use] < 0).sum()),
                pp=float(v[use].mean()*100), ci=np.percentile(rates*100, [2.5, 97.5]).tolist())


def compose(act, hand, direct, t, left):
    require(all(x.shape == t.shape for x in (act, hand, direct, left)), "composition")
    y = t ^ left
    use = (act >= 0) & (hand >= 0)
    pred = np.where(use, act ^ hand, direct)
    ae, he = act != t, hand != left
    cells = [int(np.sum(use & (ae == a) & (he == h))) for a, h in CELLS]
    back = int(((direct == y) & ~use).sum())
    require(cells[0]+cells[3]+back == int((pred == y).sum()), "cancellation")
    return pred, dict(both_right=cells[0], identity_only_wrong=cells[1], action_only_wrong=cells[2],
                      both_wrong=cells[3], fallback=int((~use).sum()), fallback_correct=back,
                      strict_correct=cells[0]+cells[3], correct=int((pred == y).sum()))


def evaluate(data):
    names = [r["noun"] for r in data]
    cols = {k: np.array([r[k] for r in data]) for k in
            ("target", "left", "side", "pose", "nearest", "screen", *ARMS)}
    t, h, y = [cols[k] for k in ("target", "left", "side")]
    require(np.array_equal(t ^ h, y), "weak target")
    all_rows = np.ones(len(data), dtype=bool)
    use = cols["pose"] >= 0
    hits, counts, mix = {}, {}, {}
    for k, truth in (("action", t), ("boxed", t), ("nearest", t), ("identity", h),
                     ("pose", h), ("screen", h), ("direct", y)):
        hits[k] = (cols[k] == truth).astype(int)
        counts[k] = dict(correct=int(sum(hits[k])), missing=int((cols[k] < 0).sum()),
                         on_pose=int(hits[k][use].sum()), by_left=[int(hits[k][h == b].sum()) for b in (0, 1)],
                         by_target=[int(hits[k][t == b].sum()) for b in (0, 1)])
    for a, b in (("action", "pose"), ("action", "identity"), ("boxed", "pose"), ("nearest", "pose")):
        k = a+"_"+b
        v, mix[k] = compose(cols[a], cols[b], cols["direct"], t, h)
        hits[k] = (v == y).astype(int)
    contrasts = {}
    for k, a, b in (("action_error_minus_pose_error", "pose", "action"),
                    ("box_gain", "boxed", "action"), ("nearest_minus_action", "nearest", "action"),
                    ("pose_minus_identity", "pose", "identity"),
                    ("joint_minus_direct", "action_pose", "direct"),
                    ("both_vlm_minus_direct", "action_identity", "direct"),
                    ("joint_box_gain", "boxed_pose", "action_pose")):
        contrasts[k] = bootstrap(hits[a]-hits[b], all_rows, names)
    prim = hits["pose"]-hits["action"]
    contrasts["primary"] = bootstrap(prim, use, names) if use.any() else None
    return dict(n=len(data), usable=int(use.sum()), counts=counts, combinations=mix, gaps=contrasts)


def conclusion(models):
    good = all(m["usable"] >= .8*m["n"] and m["n"] >= 80 and m["gaps"]["primary"] and
               m["gaps"]["primary"]["groups"] >= 20 for m in models.values())
    def direction(m):
        if not good:
            return None
        g = m["gaps"]
        low, high = g["primary"]["ci"]
        overall = g["action_error_minus_pose_error"]["pp"]
        return "action" if low > 0 and overall > 0 else "identity" if high < 0 and overall < 0 else None
    decisions = {direction(m) for m in models.values()}
    return dict(coverage_ok=bool(good), priority=next(iter(decisions)) if len(decisions) == 1 else None,
                box_supported=bool(good and all(m["gaps"]["box_gain"]["ci"][0] > 0 for m in models.values())))


def run(panel, blind, pose, bank, archive, q4, q8, out):
    captures = dict(q4=q4, q8=q8)
    scores = {k: replay(p, blind, archive, k) for k, p in captures.items()}
    require(digest(panel/"rows.json") == PANEL, "panel")
    labels = bind(panel, blind, pose, bank)
    out.mkdir()
    models, cost = {}, {}
    for k, folder in captures.items():
        data = [dict(r, **decisions(z)) for r, z in zip(labels, scores[k], strict=True)]
        dump(out/(k+".json"), data)
        models[k] = evaluate(data)
        timing = load(folder/"seal.json")
        rows = read(folder/"scores.jsonl")
        cost[k] = dict(seconds=timing["seconds"], peak_mib=timing["peak_mib"], inputs=8*len(rows),
                       smoke=32, forward=sum(r["seconds"] for r in rows),
                       tokens=sum(sum(r["tokens"]) for r in rows))
        m = models[k]
        print(k, m["n"], m["usable"], {j: a["correct"] for j, a in m["counts"].items()},
              m["combinations"]["action_pose"], m["gaps"]["primary"])
    pose_stats = dict(status={s: sum(r["status"] == s for r in labels)
                             for s in ("ok", "confidence", "bounds", "tie")},
                      median_conf=float(np.median([r["conf"] for r in labels])),
                      median_matched_error=float(np.median([r["error"] for r in labels if r["pose"] >= 0]))
                      if any(r["pose"] >= 0 for r in labels) else None)
    gate = conclusion(models)
    dump(out/"results.json", dict(models=models, decision=gate, cost=cost, pose=pose_stats))
    dump(out/"seal.json", dict(source={k: digest(p/"seal.json") for k, p in captures.items()},
         code=code() | {"mq57_score.py": digest(Path(__file__))}, files={n: digest(out/n) for n in
         ("q4.json", "q8.json", "results.json")}))
    print(gate)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "blind", "pose", "bank", "archive", "q4", "q8", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
