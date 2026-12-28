"""MQ101 training-only evidence audit. Run prepare then score per reports/mq101_audit.

Prepare aligns historical decisions without answer access. Score verifies that
snapshot before joining the allowlisted training keys, then emits aggregates.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import DATA, digest, dump
from mq30_data import decode, plan
from mq58_score import match
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require, sign

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "reports/mq101_audit/protocol.md"
PLAN = ROOT / "docs/plan/human_centric_spatial_reasoning_v1.md"
PINS = {
    "mq57": "f8131ed997aa1c14c4f605ac1acab7dad01a079cf288800a318904af4f796a1a",
    "mq60": "fc70647f4720c296bebaa1fd4681cad207f1af52a13a80806f4a51da996a1dba",
    "body": "af319db0bb3b7c16bf870a5e9a97bde1429a97ac0eb8c60bc7b2113877090b67",
    "index": "2a90eb33cf5e66751db06e147f626236b4ff20661772c6d8b17fce881e490b64",
    "decode": "99def0275e77b0c4c2a218df3b8f3e11b91a5ca00ebc59682979aa682f344946",
    "history": "29f26b8ca7df7d1b15aaa065b8f53563e197e9c17f351e3113a2d6cdb02e80ff",
    "pose": "947cbfb4640ef63ee05d81dd965feec6164dd8da8bf10564233886a5e84ab31c",
    "arms": "dca91e43e2a889d8b2aed704c97439d8bde128bedfc410e092034585893ad8d2",
    "keys": "a4173b32379a4dc565803fb3ed1c8024ac1db2c507f83b0b258ba128f3f85a4c",
    "registry": "470fe9e8abc99c6d53410185d968eb74c0ad835988487fff718830ae58e11253",
    "panel": "c65af29dd2ec99d525c17c7a1f70b24914090fb245de73db7ec6243d4f236cc4",
    "cross": "e753b8171bdd484c1a3a487a51da5b85a64ef5fcddc98e7e13f320d3de94c873",
}
QWEN = ("q4", "q8")
MODELS = QWEN + ("intern",)
PANELS = ("mirror", "transfer")
SIZES = {"hand": 240, "foot": 245, "leg": 124}
SEED = 17
REPS = 10000


def version():
    return dict(inputs=PINS, plan=digest(PLAN), protocol=digest(PROTOCOL), code=digest(Path(__file__)))


def same(x, y, label):
    require(np.array_equal(x, y), label)


def ternary(*values):
    require(all(x.ndim == 1 and x.shape == values[0].shape and
                np.isin(x, [-1, 0, 1]).all() for x in values), "invalid side")


def reorder(rows, ids):
    by_id = {r["i"]: r for r in rows}
    require(len(rows) == len(by_id) == len(ids) and set(by_id) == set(ids), "unaligned IDs")
    return [by_id[i] for i in ids]


def body_predictions(ids, part, group, source, base, body):
    public, _, _, parts = plan(source)
    rows = reorder(load(base / "inputs/rows.json"), ids)
    out = reorder(load(base / "decode/decisions.json"), ids)
    require(Counter(part) == SIZES, "family coverage")
    same(sorted(ids[part != "hand"]), np.flatnonzero(np.isin(parts, ["foot", "leg"])), "lower IDs")
    same(part, parts[ids], "family order")
    g = [r["group"] for r in rows]
    require(len(set(g)) == len(set(group)) == len(set(zip(g, group))) == 484, "group partition")
    for r in rows:
        require(r["photo"]["sha"] == public[r["i"]]["sha"] and r["part"] == parts[r["i"]]
                and bool(r["xy"]) == bool(r["h"]), "photo or candidate mismatch")
    h = np.array([r["h"] for r in rows])
    ternary(h)
    require(Counter(part[h != 0]) == dict(hand=184, foot=168, leg=83), "availability")
    columns = dict(ids=ids, part=part, group=group, h=h)
    for k in QWEN:
        v = array(body / "data" / (k + "_mirror.npz"))
        same(v["h"], h, "Qwen pose")
        direct = sign(v["direct"].mean(1))
        columns[k + "_D"] = direct
        columns[k + "_L"] = np.where(h, sign(v["screen"].mean(1)) * h, direct)
    for name, key in (("D", "D"), ("E", "EQ"), ("L", "LQ")):
        pred = np.array([v["pred"][key] for v in out])
        ternary(pred)
        if name != "D":
            same(pred[h == 0], columns["intern_D"][h == 0], "InternVL fallback")
        columns["intern_" + name] = pred
    return columns


def alternatives(e, l, h, elbow):
    """Same two IDs. Replace the selection, the assignment or both, never the fallback."""
    ternary(e, l, h, elbow)
    same(e[h == 0], l[h == 0], "different fallback")
    require(not elbow[h == 0].any(), "elbow without pair")
    flip = np.where((h != 0) & (elbow != 0), h * elbow, 1)
    return dict(E=e, L=l, I=e * flip, J=l * flip)


def prepare(source, history, body, pose, arms, base, out):
    for folder, key in ((body / "data", "body"), (base / "inputs", "index"),
                        (base / "decode", "decode"), (pose / "blind", "pose"),
                        (arms / "blind", "arms"), (history / "input", "history")):
        seal(folder, PINS[key])
    meta = array(body / "data/meta.npz")
    full = body_predictions(**meta, source=source, base=base, body=body)
    target = array(history / "input/target.npz")
    hand = full["part"] == "hand"
    same(target["ids"], full["ids"][hand], "hand order")
    bundle = {"body": full}
    for panel in PANELS:
        p = array(pose / "blind" / f"{panel}.npz")
        h, state = p["hand"], p["state"]
        same(h != 0, state == 3, "pair state")
        require(len(h) == (240 if panel == "mirror" else 242), "hand panel")
        if panel == "mirror":
            same(p["group"], target["cluster"], "hand group")
            same(full["h"][hand], h, "hand pose")
        for k in QWEN:
            a = array(arms / "blind" / f"{panel}_{k}.npz")
            rows = np.flatnonzero(h)
            same(a["rows"], rows, "paired rows")
            same(a["h"], h[rows], "pair order")
            fallback = np.where(abs(state) == 1, state, a["direct"])
            same(a["E"][h == 0], fallback[h == 0], "archive fallback")
            if panel == "mirror":
                same(a["direct"], full[k + "_D"][hand], "direct order")
                same(a["old"][rows], full[k + "_L"][hand][rows], "archived anonymous")
            arms4 = alternatives(a["E"], a["L"], h, p["elbow"])
            bundle[f"{panel}_{k}"] = dict(**arms4, h=h, state=state, group=p["group"],
                                          D=a["direct"], old=a["old"], elbow=p["elbow"])
    out.mkdir()
    files = {}
    for name, values in bundle.items():
        file = out / (name + ".npz")
        np.savez(file, **values)
        files[file.name] = digest(file)
    dump(out / "seal.json", dict(version=version(), files=files))
    print("Sealed predictions", digest(out / "seal.json"))


def paired(old, new, y, group=None):
    """Net paired difference in percentage points. Resample source clusters, not rows."""
    ternary(old, new, y)
    require(len(y) > 0 and y.all(), "empty or missing truth")
    change = (new == y).astype(int) - (old == y).astype(int)
    result = dict(gain=int(sum(change > 0)), harm=int(sum(change < 0)),
                  net=int(change.sum()), pp=round(100 * change.mean().item(), 3))
    if group is not None:
        same(group.shape, y.shape, "groups")
        _, inverse = np.unique(group, return_inverse=True)
        n, net = np.bincount(inverse), np.bincount(inverse, weights=change)
        rng = np.random.default_rng(SEED)
        bootstrap = []
        for _ in range(REPS // 100):
            idx = rng.integers(len(n), size=(100, len(n)))
            bootstrap.extend(100 * net[idx].sum(1) / n[idx].sum(1))
        result["ci95_pp"] = np.round(np.percentile(bootstrap, [2.5, 97.5]), 3).tolist()
    return result


def body_table(data, y):
    result = {}
    dual = data["h"] != 0
    for name in ("all", *SIZES):
        take = np.ones(len(y), bool) if name == "all" else data["part"] == name
        group = data["group"][take]
        row = dict(n=int(take.sum()), pairs=int(sum(take & dual)), groups=len(set(group)))
        for k in MODELS:
            pred = {x: data[k + "_" + x] for x in "DLE" if k + "_" + x in data}
            d = pred["D"]
            row[k] = {}
            for label, p in pred.items():
                same(p[~dual], d[~dual], "body fallback")
                ok = p == y
                value = dict(correct=int(sum(take & ok)), unanswered=int(sum(take & (p == 0))),
                             pair_errors=int(sum(take & dual & ~ok)),
                             fallback_errors=int(sum(take & ~dual & ~ok)),
                             error_groups=len(set(data["group"][take & ~ok])))
                if label != "D":
                    value["vs_D"] = paired(d[take], p[take], y[take], group)
                row[k][label] = value
        result[name] = row
    return result


def ceiling(data, y):
    arms = {k: data[k] for k in "ELIJ"}
    e = arms["E"]
    dual = data["h"] != 0
    ok = {k: p == y for k, p in arms.items()}
    recoverable = np.logical_or.reduce(list(ok.values()))
    won = {k: int(v.sum()) for k, v in ok.items()}
    best = max(won.values())
    rescue = {k: v & ~ok["E"] for k, v in ok.items()}
    require(not (recoverable & ~dual & ~ok["E"]).any(), "unavailable repair")
    return dict(n=len(y), pairs=int(dual.sum()), singles=int(sum(abs(data["state"]) == 1)),
                elbow_available=int(sum(data["elbow"] != 0)),
                direct=int(sum(data["D"] == y)), correct=won,
                vs_E={k: paired(e, p, y) for k, p in arms.items() if k != "E"},
                L_version_diff=int(sum(data["old"] != data["L"])),
                fixed_best=best, hindsight=int(recoverable.sum()),
                gap_pp=round(100 * (int(recoverable.sum()) - best) / len(y), 3),
                both_single_rescues=int(sum(rescue["L"] & rescue["I"])),
                joint_only=int(sum(rescue["J"] & ~rescue["L"] & ~rescue["I"])),
                ideal_pair_answer=int(sum(dual | ok["E"])),
                residual_pair_errors=int(sum(dual & ~recoverable)),
                unchanged_fallback_errors=int(sum(~dual & ~ok["E"])))


def wrist_cell(rows):
    """One row per photo. Missing matches cannot be counted as right or wrong."""
    def subset(mask):
        matched = [r for r in rows if r["ref"] and mask(r)]
        wrong = [r for r in matched if r["ref"] != r["pose"]]
        return dict(comparable=len(matched), disagreements=len(wrong),
                    disagreement_photos=len({r["sha"] for r in wrong}))

    require(len({r["sha"] for r in rows}) == len(rows), "duplicate photo across panels")
    matched = subset(lambda r: True)
    return dict(photos=len(rows), nouns=len({r["noun"] for r in rows}),
                unmatched=len(rows) - matched["comparable"], matched=matched,
                located=subset(lambda r: r["located"]),
                strict_located=subset(lambda r: r["located"] and r["strict"]))


def wrist_row(r, joint, points):
    require(r["sha"] == joint["sha"] and not joint["evidence_verified"]
            and not r["shared"], "reference provenance")
    left, right = joint["joints"][9:11]
    swap, located = (-1, False) if points is None else match(points, r["wrists"])
    return dict(sha=r["sha"], noun=r["noun"], strict=r["strict"], located=located,
                ref=0 if swap < 0 else 1 - 2 * swap, pose=1 - 2 * int(left[0] > right[0]))


def wrists(first, second, history, registry, cross, keys, transfer):
    """Recompute eligible historical matches against independent annotated wrist positions."""
    reg = load(registry / "final/rows.json", PINS["registry"])
    train = array(history / "input/train.npz")
    panels = {}
    for i, (name, folder, n) in enumerate((("mq57", first, 112), ("mq60", second, 242))):
        joints = load(folder / "pose/joints.json", PINS[name])
        rows = sorted((r for r in reg if r["panel"] == i), key=lambda r: r["pos"])
        same([r["pos"] for r in rows], range(n), "panel order")
        indices = np.flatnonzero(train["block"] == i)
        use = dict(zip(train["row"][indices], indices))
        require(len(use) == len(indices) and set(use) <= set(range(n)), "HICO rows")
        checks = []
        for pos, (r, j) in enumerate(zip(rows, joints, strict=True)):
            pts = sorted(w[:2] for w in j["joints"][9:11]) if pos in use else None
            item = wrist_row(r, j, pts)
            if pos in use:
                q = use[pos]
                require(r["sha"] == train["sha"][q] and r["noun"] == train["noun"][q]
                        and train["y"][q] == 2 * r["y"] - 1 and item["ref"] == train["ref"][q]
                        and item["pose"] == train["h"][q] and item["located"] == train["located"][q],
                        "historical wrist match")
            checks.append(item)
        panels[name] = checks
        if i:
            same(keys["y"], [2 * r["y"] - 1 for r in rows], "transfer targets")
            same(keys["noun"], [r["noun"] for r in rows], "transfer order")
            same(keys["ref"], [r["ref"] for r in checks], "transfer match")
            same(keys["strict"], [r["strict"] and r["located"] for r in checks], "strict subset")
            for pos in use:
                require(transfer["h"][pos] == checks[pos]["pose"], "transfer orientation")

    seal(cross / "panel", PINS["panel"])
    require(seal(cross / "pose", PINS["cross"])["source"] == PINS["panel"], "cross version")
    truth = load(cross / "panel/answers.json")
    jobs, roles, joints = [load(cross / "pose" / f"{key}.json") for key in ("jobs", "map", "joints")]
    eligible = {(r["sha"], r["person"], r["noun"]): r for r in reg
                if r["new"] and r["strict"] and not r["shared"]}
    checks = []
    for t, role, j in zip(truth, roles, joints, strict=True):
        r = eligible[(t["sha"], t["person_id"], t["noun"])]
        require(r["wrists"] == t["wrists"] and r["y"] == t["y"]
                and jobs[role["direct"]]["sha"] == t["sha"], "cross linkage")
        pts = None
        if role["count"] == 2 and role["action"]:
            job = jobs[role["action"][0]]
            require(job["sha"] == t["sha"], "cross points")
            pts = job["points"]
        checks.append(wrist_row(r, j, pts))
    require(len(checks) == 68, "cross panel")
    panels["mq87"] = checks
    all_rows = sum(panels.values(), [])
    return {k: wrist_cell(v) for k, v in dict(**panels, all=all_rows).items()}, {r["sha"] for r in all_rows}


def answers(source, ids):
    public, idx, _, _ = plan(source)
    path = DATA / "train_gold.jsonl"
    require(digest(path) == load(DATA / "manifest.json")["outputs"][path.name], "train answers")
    keys = [idx[i]["id"] for i in ids]
    require(len(set(keys)) == len(keys) == 609, "whitelist")
    with path.open("rb") as stream:
        gold = decode(stream, set(keys))
    return np.array([gold[k] for k in keys]), {public[i]["sha"] for i in ids}


def score(source, first, second, history, registry, paths, cross, frozen, pin, out):
    info = seal(frozen, pin)
    require(info["version"] == version(), "protocol or reader changed")
    seal(history / "input", PINS["history"])
    seal(paths / "data/keys", PINS["keys"])
    full = array(frozen / "body.npz")
    y, photos = answers(source, full["ids"])
    table = body_table(full, y)
    transfer = array(frozen / "transfer_q4.npz")
    key = array(paths / "data/keys/q4_score.npz")
    support, hico = wrists(first, second, history, registry, cross, key, transfer)
    require(photos.isdisjoint(hico), "photo overlap")
    panels = {}
    for p in PANELS:
        panels[p] = {}
        for k in QWEN:
            a = array(frozen / f"{p}_{k}.npz")
            if p == "mirror":
                truth = y[full["part"] == "hand"]
            else:
                ref = array(paths / "data/keys" / (k + "_score.npz"))
                for field in ("y", "noun", "ref", "strict"):
                    same(ref[field], key[field], "cross-model reference")
                same(ref["noun"], a["group"], "transfer ordering")
                same(a["h"], transfer["h"], "transfer pose")
                truth = ref["y"]
            panels[p][k] = ceiling(a, truth)
    errors = support["all"]["matched"]["disagreement_photos"]
    # No admitted independent action labels or independent repair observations in this archive.
    gates = dict(min_errors=100, min_source_groups=30, min_real_gap_pp=5,
                 identity_disagreement_photos=errors, identity_error_count_pass=errors >= 100,
                 independent_action_evidence=False, independent_joint_errors=None,
                 real_equal_cost_gap_pp=None, advance=False)
    result = dict(version=version(), frozen=pin, seed=SEED, replicates=REPS,
                  mirror_unique_photos=len(photos), shared_exact_photos=len(photos & hico),
                  mirror=table, wrists=support, proxies=panels, gates=gates)
    dump(out, result)
    print("D/L", {k: [table["all"][k][x]["correct"] for x in "DL"] for k in MODELS})
    print("Wrist order", support["all"])
    print("Hindsight gaps (pp)", {p: [panels[p][k]["gap_pp"] for k in QWEN] for p in PANELS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("paths", type=Path, nargs=7, metavar="DIR")
    audit = sub.add_parser("score")
    audit.add_argument("paths", type=Path, nargs=8, metavar="DIR")
    audit.add_argument("pin")
    audit.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(*args.paths)
    else:
        score(*args.paths, args.pin, args.output)
