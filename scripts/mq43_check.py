"""No-forward verification of hand and lower interfaces for MQ43.

mq43_check.py MQ16 MQ8 MQ37_RUN MQ31_RUN MQ32_RUN MQ30_FIT MQ42_STREAM NEW.json
Use --models DIR to also batch synthetic marked views through local processors.
No annotations or QA scoring. Synthetic results are never exported as predictions.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import checked, dump, pair
from mq16_fit import require
from mq30_data import plan
from mq33_inputs import rows as lower_rows
from mq34_joint import frozen, reconstruct
from mq34_target import evidence
from mq34_views import fingerprint, specifications, settings
from mq34_vlm import processor, batch
from mq39_inputs import rows
from mq39_track import STATES, state_of
from mq43_decide import decisions, thresholds, MODELS
from mq43_views import view, decode, CROPS


def fixture(row, public, demo):
    _, im, a, _ = row
    xy, side = pair(a, *im["size"])
    w, h = im["size"]
    example = [[w/4, h/3], [3*w/4, h/3]]
    state = STATES[state_of(a, im["size"])]
    choices = {key: dict(left_index=side, recovery=False) for key in CROPS}
    area = dict.fromkeys(CROPS, xy)
    if demo:
        area["track"] = example
        choices["track"] = dict(left_index=1, recovery=state in ("left", "right"))
        area["largest"] = []
        choices["largest"] = dict(recovery=False)
    return view(row, public, area, dict(subject_verified=False, fallback="H", choices=choices,
                                        original=state))


def history(jobs, orders, archive, key, idx):
    raw = {(r["id"], r["view"]): r for r in checked(archive/key, "logits.jsonl", "seal.json")}
    records = []
    for i, _, queries, _ in jobs:
        for q in queries:
            name = q[0] if q[2] is None else "act"+str(q[3])
            saved = raw[idx[i]["id"], name]
            token = fingerprint(i, q)
            require(token["prompt_sha"] == saved["prompt_sha"], "old prompt")
            records.append(dict(token, scores=saved["scores"]))
    return decode(jobs, orders, records)


def lower_fixture(first, second, public):
    jobs, details, raw = [], [], []
    for j, im, act, _ in lower_rows(first, second, "full"):
        i = im["index"]
        w, h = im["size"]
        a = [[w/4, h/2], [w*3/4, h/2]]
        b = [[w/4, h/3], [w*3/4, h/3]]
        points = dict(frame=a if j % 2 else [], question=b if j % 3 else [])
        queries, slots = specifications(public[i], act["part"], points)
        jobs.append((i, im, queries, slots))
        marks = {k: dict(middle=dict(reason="ok", left_index=j % 2) if v else dict(reason="missing"))
                 for k, v in points.items()}
        details.append(dict(fallback="H", subject_verified=False, marks=marks))
        raw.extend(dict(fingerprint(i, q), scores=list(range(10))) for q in queries)
    return np.array([j[0] for j in jobs]), evidence(jobs, raw, details)


def run(base, archive, prior, first, second, fit, stream, out, models=None):
    public, idx, folds, _ = plan(base)
    cohort = rows(base, archive, prior, "full")
    jobs, orders = zip(*(fixture(r, public[r[0]], False) for r in cohort))
    ids = np.array([j[0] for j in jobs])
    smoke = rows(base, archive, prior, "smoke")
    sample = [fixture(r, public[r[0]], True)[0] for r in smoke]
    queries = [(i, im, spec) for i, im, specs, _ in sample for spec in specs]
    lower, dummy = lower_fixture(first, second, public)
    result = dict(forward=False, hand=len(ids), lower_synthetic=len(lower),
                  smoke_synthetic=len(smoke), models={})
    for key in MODELS:
        data, params = frozen(fit, key)
        hand = data["index"][data["marked"]]
        require(np.array_equal(hand, ids), "hand order")
        cuts, expected = thresholds(stream, key, folds[hand])
        obs = history(jobs, orders, archive, key, idx)
        ref = reconstruct(archive, key, public, idx, ids)
        for branch in obs.values():
            for a, b in zip(branch, ref):
                np.testing.assert_array_equal(a, b)
            chosen = decisions(data, params, cuts, ids, folds, branch)
            require(np.array_equal(chosen["selected"], expected), "hand threshold replay")
        for v in dummy.values():
            p = decisions(data, params, cuts, lower, folds, v)
            require((p["h"] == 0).any() and (p["h"] != 0).any(), "fallback test")
        summary = dict(hand_views=sum(len(j[2]) for j in jobs), hand_routes=len(obs),
                       lower_routes=len(dummy), synthetic_requests=len(queries))
        if models:
            cfg = settings(archive, key)
            pro = processor(models, cfg)
            counts = []
            for j in range(0, len(queries), 4):
                batch_data = batch(pro, queries[j:j+4])
                counts.extend(batch_data["attention_mask"].sum(1).tolist())
            require(len(counts) == len(queries), "processor")
            summary.update(processed=len(counts), token_range=[min(counts), max(counts)])
        result["models"][key] = summary
    dump(out, result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "prior", "first", "second", "fit", "stream", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--models", type=Path)
    run(**vars(parser.parse_args()))
