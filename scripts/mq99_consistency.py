"""MQ99 label-free audit of swap consistency, independent of the score gate.

python -B scripts/mq99_consistency.py history MQ91_RUN OUT.json
python -B scripts/mq99_consistency.py capture MQ91_RUN OUT.json --ready PREP --gpu GPU --pin SHA
The latter consumes only complete sealed MQ99 outputs. No train labels are read.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq77_inputs import seal
from mq77_policy import require, sign
from mq91_backend import REVISION, SEED
from mq91_stats import interval
from mq91_views import active
from mq99_capture import inputs, READY, validate
from mq99_decode import independent
from mq99_design import PLAN, PREV, ARMS, code, decode, population, specs
from mq99_prepare import historical

SPEC = Path(__file__).resolve().parents[1]/"reports/mq99_decode/consistency_plan.md"
HASH = "295e568974444adec07f3b06cfda09e6a54cdc0f6b50279384a18a014dbd5d1d"
CONDITIONS = ("Q", "W", "Qm", "Wm")
BASIS = np.array([[1, 1, 1, 1], [1, 1, -1, -1],
                  [1, -1, 1, -1], [1, -1, -1, 1]], dtype=float)


def projection(aligned):
    """Project in aligned margin space only. This is not parameter training."""
    x = np.asarray(aligned, dtype=float)
    require(x.ndim == 2 and x.shape[0] and x.shape[1] in (2, 4) and
            np.isfinite(x).all(), "aligned margins")
    n, k = x.shape
    mean = x.mean(1)
    v = sign(x)
    changed = np.any(v != sign(mean)[:, None], axis=1)
    tied = (v == 0).any(1)
    stable = ~tied & (np.abs(v.sum(1)) == k)
    projected = np.broadcast_to(mean[:, None], x.shape)
    require(np.array_equal(projected.mean(1), mean), "projection drift")
    dist = ((x-mean[:, None])**2).mean(1)
    return dict(n=n, all_agree=int(stable.sum()), any_tie=int(tied.sum()),
                mixed_no_ties=int((~stable & ~tied).sum()),
                mean_squared_residual=float(dist.mean()), rows_with_view_changes=int(changed.sum()),
                projected_all_agree=int((sign(mean) != 0).sum()), projected_mean_squared_residual=0.,
                changed_pooled=int((sign(projected.mean(1)) != sign(mean)).sum()))


def location(votes, groups):
    """Paired stability, not correctness. Each record is a source question."""
    v = np.asarray(votes)
    require(v.shape == (len(groups), 4, 2) and np.isin(v, (-1, 0, 1)).all(), "vote panel")
    agree = np.prod(v, axis=2) == 1
    diff = agree.astype(int) @ np.array([1, -1, -1, 1])
    stable = agree.all(1)
    fixed = (v == v[:, :1, :1]).all((1, 2))
    anchor = v[:, :, 0]
    out = dict(by_condition=agree.sum(0).tolist(), all_stable=int(stable.sum()),
               all_stable_same_side=int((fixed & stable).sum()),
               both_stable_but_changed_question=[
                   int((agree[:, k] & agree[:, k+1] & (anchor[:, k] != anchor[:, k+1])).sum())
                   for k in (0, 2)],
               interaction=interval(diff, groups))
    return out, diff


def history(root):
    rows, ids, _ = population(root)
    old, _ = historical(root, rows)
    subset = [j for j in ids if active(rows[j])]
    groups = np.array([rows[j]["linked"] for j in subset])
    require(len(subset) == 399 and len(set(groups)) == 90, "historical support")
    projected, panels, effects = {}, {}, {}
    for arm in ("L", "E", "N"):
        key = arm+"Q"
        values = np.array([old[j]["strength"][key] for j in ids])
        require(np.array_equal(sign(values.mean(1)), [old[j]["pred"][key] for j in ids]),
                "old vote")
        projected[arm] = projection(values)
        if arm != "N":
            votes = [[old[j]["votes"][arm+k] for k in CONDITIONS] for j in subset]
            panels[arm], effects[arm] = location(votes, groups)
    return dict(mode="history", mq91=PREV, paired=len(ids), complete=len(subset),
                projection=projected, conditions=list(CONDITIONS), location=panels,
                E_minus_L=interval(effects["E"]-effects["L"], groups), seed=SEED, draws=10000)


def decompose(x):
    """Two axes in physical paint / A-side order. Return four signed contrasts."""
    x = np.asarray(x, dtype=float)
    require(x.ndim == 3 and x.shape[1:] == (2, 2) and x.shape[0] > 0 and
            np.isfinite(x).all(), "two-by-two margins")
    flat = x.reshape(len(x), 4)
    coef = flat @ BASIS.T / 4
    np.testing.assert_allclose(coef @ BASIS, flat, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose((coef**2).sum(1), (flat**2).mean(1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(coef[:, 0], flat.mean(1), rtol=1e-12, atol=1e-12)
    return coef


def cells(x):
    coef = decompose(x)
    x = np.asarray(x, dtype=float)
    v = sign(x)
    paint = sign(x.mean(2))
    order = sign(x.mean(1))
    both = (np.prod(paint, axis=1) == 1) & (np.prod(order, axis=1) == 1)
    flip = (v.max((1, 2)) > 0) & (v.min((1, 2)) < 0)
    tie = (v == 0).any((1, 2))
    unanimous = np.abs(v.sum((1, 2))) == 4
    require(np.all(unanimous <= both) and np.all(~both | flip | tie | unanimous), "partition")
    return dict(orthogonal_mean_square=dict(zip(("pooled", "paint", "A_side", "joint"),
                                                (coef**2).mean(0).tolist())),
                projection=projection(x.reshape(len(x), 4)),
                stable_marginals=int(both.sum()), unanimous=int(unanimous.sum()),
                hidden_flip_no_tie=int((both & flip & ~tie).sum()),
                hidden_flip_with_tie=int((both & flip & tie).sum()),
                hidden_tie_only=int((both & ~flip & tie).sum()),
                paint_at_fixed_A=(v.prod(1) < 0).sum(0).tolist(),
                order_at_fixed_paint=(v.prod(2) < 0).sum(0).tolist())


def capture(root, ready, gpu, pin):
    """Reject partial files, drifted pilots and input or output changes."""
    rows, tasks, small = inputs(root, ready)
    meta = seal(gpu/"capture", pin)
    pilot = seal(gpu/"pilot", meta["pilot"])
    checks, all_cells = {}, []
    for stage, m, ids in (("pilot", pilot, small), ("capture", meta, list(tasks))):
        require(m["mode"] == stage and m["code"] == code(("mq99_wire", "mq99_capture"))
                and m["plan"] == PLAN and m["prepared"] == READY and m["model"] == REVISION
                and m["seed"] == SEED and m["metrics"]["inputs"] == 8*len(ids), "model or input")
        saved = read(gpu/stage/"raw.jsonl")
        for i, (j, rec) in enumerate(zip(ids, saved, strict=True)):
            r = rows[j]
            x = validate(rec, r, tasks[j], i if stage == "pilot" else None)
            if stage == "pilot":
                checks[j] = x
                continue
            if j in checks:
                require(np.max(np.abs(checks.pop(j)-x)) <= .25, "pilot mismatch")
            jobs = specs(r)
            values = independent(r, jobs, x)
            z = decode(jobs, x)
            require(np.array_equal(values, z["margin"]) and
                    np.array_equal(sign(values.mean((1, 2))), z["vote"]), "semantic alignment")
            all_cells.append(values)
    require(not checks and len(all_cells) == 435, "incomplete")
    scores = np.array(all_cells)
    return dict(mode="capture", source=pin, arms={k:cells(scores[:, i]) for i, k in enumerate(ARMS)})


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("history", "capture"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--gpu", type=Path)
    parser.add_argument("--pin")
    a = parser.parse_args()
    require(digest(SPEC) == HASH and not a.out.exists(), "spec or output")
    if a.mode == "history":
        require(not any((a.ready, a.gpu, a.pin)), "unexpected model files")
        report = history(a.root)
    else:
        require(all((a.ready, a.gpu, a.pin)), "supply all three inputs")
        report = capture(a.root, a.ready, a.gpu, a.pin)
    dump(a.out, dict(audit=HASH, protocol=PLAN, **report))
    print(a.mode, a.out, digest(a.out))


if __name__ == "__main__":
    run()
