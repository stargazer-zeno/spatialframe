"""Reconstruct historical HICO prompts and scores, then freeze MQ118 policies.

python -B scripts/mq118_decode.py SELECTED PIN MQ57 MQ58 MQ59 MQ60 MQ83 MQ84 MQ87 \
    D4 D8 L4 L8 W4 W8 T4 T8 CAP87 NEW
The eight run paths are MQ57 through MQ60 in order. No new model forward.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq60_capture import inputs
from mq77_inputs import MODELS, SEALS, load, seal, capture
from mq77_policy import require, sign, order
from mq90_inputs import BLIND, TIMING, CROSS, frozen
import mq118_select as select

WEAK_SCORE = "4c34da7e5e7d4604130a1204ffc2b4ae32ff9c8a1c5e28994597fecaa01d7582"
BASE = ("S", "C", "F", "D")
WEAK = ("W", "WF")
same = np.testing.assert_array_equal


def banks(roots, runs, crossed):
    out = {}
    files = ("blind/seal.json", "geometry/jobs.json", "inputs/jobs.json", "pose/jobs.json")
    for j, (src, pin, path) in enumerate(zip(roots, (*SEALS[:2], WEAK_SCORE, SEALS[2]), files, strict=True)):
        meta = load(src/"score/seal.json", pin)
        stream = {}
        for index, model in enumerate(MODELS):
            key = meta["captures" if j == 3 else "source"][model]
            run = runs[2*j+index]
            n = 112 if j == 0 else len(load(src/path))
            z, t, rev = capture(run, key, model, src/path, n)
            records = read(run/"scores.jsonl")
            require(z.shape == (n, 8 if j == 0 else 2, 10), "logits")
            stream[model] = (z, t, [r["stamp"] for r in records])
            require(out.setdefault(model, rev) == rev, "model change")
        out[j] = stream
    cost = load(crossed/"blind/cost.json")
    out[4] = {}
    for m in MODELS:
        root = runs[-1]/m
        seal(root, cost[m]["seal"])
        require(load(root/"config.json")["revision"] == out[m] == cost[m]["revision"], "revision")
        data = read(root/"scores.jsonl")
        require(len(data) == 68 and all(r["i"] == i for i, r in enumerate(data)), "crossed order")
        out[4][m] = data
    return out


def observe(bank, stream, job, role, view, flip):
    """Bind every physical prompt to both captures before using its paired logits."""
    _, stamps = inputs(view)
    votes, cost = [], []
    for model in MODELS:
        if stream == 4:
            rec = bank[4][model][job]
            z, tok = rec["arms"][role]["scores"], rec["arms"][role]["tokens"]
            fingerprint = rec["stamps"][role]
        else:
            scores, lengths, saved = bank[stream][model]
            z, tok, fingerprint = scores[job, :2], lengths[job, :2], saved[job][:2]
        require(stamps == fingerprint and len(tok) == 2 and min(tok) > 0, "prompt match")
        margin = order([z], choice=role == "D").mean()
        votes.append(int(sign(margin))*(1-2*flip))
        cost.append(int(sum(tok)))
    return votes, cost


def reconstruct(rows, roots, a, b, c, bank):
    fields = ("image", "sha", "size", "name", "person")
    source, original, weak, transfer = roots
    jobs = [load(r/f) for r, f in ((original, "geometry/inputs.json"), (original, "geometry/jobs.json"),
                                  (weak, "inputs/jobs.json"), (transfer, "pose/jobs.json"),
                                  (c, "pose/jobs.json"))]
    raw = []
    for j, panel in enumerate(select.PANELS):
        block = [r for r in rows if r["panel"] == panel]
        old = frozen(panel, a, b, c, np.array([r["state"] for r in block]), np.array([r["h"] for r in block]),
                     [r["name"] for r in block])
        for i, r in enumerate(block):
            slot = (0, 3, 4)[j]
            v = jobs[slot][r["direct"]]
            require(r["i"] == i and all(r[k] == v[k] for k in fields if k != "image"), "person binding")
            job = i if slot == 4 else r["direct"]
            direct = dict({k: v[k] for k in fields}, i=i, points=[])
            d, dt = observe(bank, slot, job, "D", direct, 0)
            s, st = d, dt
            if r["primary"]:
                idx, flip = r["primary"]
                stream = 1 if j == 0 else slot
                require(1-2*flip == r["h"], "hand mapping")
                s, st = observe(bank, stream, i if j == 2 else idx, "L", jobs[stream][idx], flip)
            if abs(r["state"]) == 1:
                s, st = [r["state"]]*2, [0, 0]
            same(d, [old[k][i]["D"] for k in MODELS])
            same(s, [old[k][i]["L"] for k in MODELS])
            w, wt = d, dt
            if r["weak"]:
                idx, flip = r["weak"]
                stream = 2 if j == 0 else 3
                w, wt = observe(bank, stream, idx, "W", jobs[stream][idx], flip)
            raw.append((d, dt, s, st, w, wt))
    return {k: np.array(v, dtype=int) for k, v in zip(("direct", "dt", "base", "st", "weak", "wt"),
                                                     zip(*raw), strict=True)}


def policies(d):
    single, selected = d["single"], d["selected"]
    supported = d["panel"] != "crossed"
    require(not (selected & ~single).any() and not (d["available"] & ~(single & supported)).any(), "scope")
    for a, mask in (("D", np.ones_like(single)), ("S", np.zeros_like(single)), ("C", selected),
                    ("F", single), ("W", selected), ("WF", single)):
        use_weak = a in WEAK
        votes, cost = (("weak", "wt") if use_weak else ("direct", "dt"))
        d[a] = np.where(mask[:, None], d[votes], d["base"])
        d[a+"_tokens"] = np.where(mask[:, None], d[cost], d["st"])
        if use_weak:
            # No weak-wrist comparison exists for the crossed panel.
            d[a][~supported] = 0
            d[a+"_tokens"][~supported] = 0


def scopes(d):
    panels = d["panel"]
    return dict(all=np.ones(len(panels), bool), paired=panels != "crossed",
                **{k: panels == k for k in select.PANELS})


def budgets(d):
    result = {}
    for name, mask in scopes(d).items():
        arms = BASE if name in ("all", "crossed") else BASE+WEAK
        group = {}
        for a in arms:
            t = d[a+"_tokens"][mask]
            counts = 2*(t > 0).sum(0)
            require(counts[0] == counts[1], "logical input parity")
            group[a] = dict(inputs=int(counts[0]), tokens=t.sum(0).tolist(),
                            changes=(d[a][mask] != d["S"][mask]).sum(0).tolist())
        result[name] = group
    return result


def main(root, pin, paths):
    first, middle, weak, second, a, b, c, *runs, out = paths
    info = seal(root, pin)
    require(info["code"] == digest(Path(select.__file__)) and info["plan"] == digest(select.PLAN), "route")
    for folder, key in zip((a, b, c), (BLIND, TIMING, CROSS), strict=True):
        seal(folder/"blind", key)
    rows = load(root/"rows.json")
    roots = first, middle, weak, second
    bank = banks(roots, runs, c)
    d = reconstruct(rows, roots, a, b, c, bank)
    for k in ("panel", "name", "sha", "state", "selected"):
        d[k] = np.array([r[k] for r in rows])
    d.update(single=abs(d["state"]) == 1, available=np.array([bool(r["weak"]) for r in rows]))
    policies(d)
    out.mkdir()
    budget = budgets(d)
    dump(out/"budget.json", budget)
    np.savez(out/"votes.npz", **d)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), plan=digest(select.PLAN), selected=pin,
                               versions={m: bank[m] for m in MODELS}, files={p.name: digest(p) for p in out.iterdir()}))
    print(budget["all"], budget["paired"], digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("pin")
    cli.add_argument("paths", type=Path, nargs=17)
    main(**vars(cli.parse_args()))
