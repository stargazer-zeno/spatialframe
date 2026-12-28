"""Audit MQ133 from original prompts, switches and separate endpoint products.

python -B scripts/mq133_audit.py MQ16 MQ132 BLIND PIN RESULTS SHA NEW_JSON
Compares all outcome tables and 24-order means against the quadratic expansion.
Only aggregate counters and consistency checks are written.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump
from mq30_data import plan
from mq77_inputs import load
from mq77_policy import require
from mq101_audit import answers
from mq132_audit import reconstruct
from mq132_score import frozen
from mq133_lock import NAMES, PRIOR, ROUTES, read_locked
from mq133_score import PARTS

same = np.testing.assert_array_equal


def expansion(cube):
    """Möbius inversion on four bits. Only unary and binary terms may survive."""
    coefs = cube.astype(int).copy()
    for b in (1, 2, 4, 8):
        for m in range(16):
            if m & b:
                coefs[:, m] -= coefs[:, m-b]
    higher = [m for m in range(16) if m.bit_count() > 2]
    require(not coefs[:, higher].any(), "order exceeds two")
    return coefs


def independently(cube, changes, edges=None, switch=None):
    """Multiply the per-image changes, never awarding two shares for one switch."""
    coefs = expansion(cube)
    charge = []
    for i in (1, 2, 4, 8):
        share = coefs[:, i].astype(float)
        for j in (1, 2, 4, 8):
            if j == i:
                continue
            expected = np.zeros_like(share)
            if edges is not None:
                a, b = edges.T
                mask = ((switch[a] == i) & (switch[b] == j)) | ((switch[a] == j) & (switch[b] == i))
                expected[mask] = changes[a[mask]]*changes[b[mask]]
            same(expected, coefs[:, i+j])
            share += expected/2
        charge.append(share)
    shares = np.stack(charge, axis=1)
    same(shares.sum(1), cube[:, -1].astype(int)-cube[:, 0])
    return shares, coefs


def close(a, b):
    np.testing.assert_allclose(a, b, atol=0.000051, rtol=0)


def verify(t, hit, share, coefs, repeat=None, keys=None):
    from collections import Counter
    require(len(hit) == t["n"], "denominator")
    if keys is None:
        w = np.ones(len(hit))
    else:
        counts = Counter(keys)
        w = np.asarray([1/counts[k] for k in keys])
    close(w.sum(), t["units"])
    weights = 100*w/w.sum()
    for m, name in enumerate(NAMES):
        row = t["arms"][name]
        same(row["hits"], hit[:, m].sum(0))
        same(row["gain"], (hit[:, m] > hit[:, 0]).sum(0))
        same(row["harm"], (hit[:, m] < hit[:, 0]).sum(0))
        close(row["pct"], weights @ hit[:, m])
        close(row["pp"], weights @ (hit[:, m].astype(int)-hit[:, 0]))
        if repeat is not None:
            same(row["repeated"], repeat[:, m].sum(0))
            same(row["reversed"], (~(hit[:, m] | repeat[:, m])).sum(0))
            close(row["same_pct"], weights @ repeat[:, m])
            if m.bit_count() == 2:
                stats = t["interactions"][name]
                same(stats["positive"], (coefs[:, m] > 0).sum(0))
                same(stats["negative"], (coefs[:, m] < 0).sum(0))
    for j, name in enumerate("GDSR"):
        c = t["contributions"][name]
        close(c["avg_pp"], weights @ share[:, j])
        bit = 1 << j
        close(c["alone_pp"], weights @ coefs[:, bit])
        close(c["removal_pp"], weights @ (hit[:, 15].astype(int)-hit[:, 15-bit]))


def audit_pairs(result, d, blocks, ok, delta, switch, pos):
    edges = np.array([edge for b in blocks for edge in b[pos]])
    a, b = edges.T
    q = d["prompt"][a]
    hit = ok[a] & ok[b]
    repeated = ok[a] ^ ok[b]
    share, coef = independently(hit, delta, edges, switch)
    same(expansion(repeated)[:, [3, 5, 6, 9, 10, 12]], -2*coef[:, [3, 5, 6, 9, 10, 12]])
    big = max(len(b[pos]) for b in blocks)
    omit = {d["prompt"][b[0][0]] for b in blocks if len(b[pos]) == big}
    require(result["largest_edges"] == big and result["tied_at_max"] == len(omit), "max count")
    for k, ix in dict(all=q >= 0, **{k: d["part"][b] == k for k in PARTS},
                      drop_largest=~np.isin(q, list(omit))).items():
        verify(result[k], hit[ix], share[ix], coef[ix], repeated[ix], q[ix] if pos == 2 else None)
    return edges, omit


def main(source, previous, folder, pin, results, sha, out):
    report = load(results, sha)
    d, locked = read_locked(previous, folder, pin)
    public, idx, _, _ = plan(source)
    ids = d["ids"]
    text = [(public[i]["question"], tuple(public[i]["options"])) for i in ids]
    raw = [idx[i]["group"] for i in ids]
    y, photos = answers(source, ids)
    require(photos == set(d["sha"]), "photo whitelist")
    same([public[i]["sha"] for i in ids], d["sha"])
    blocks = reconstruct(text, raw, y, np.ones(len(y), bool))
    base = frozen(previous, PRIOR)[1]
    ok = locked["votes"] == y[:, None, None]
    delta = (base["M"] == y[:, None]).astype(int)-(base["L"] == y[:, None])
    route = dict(geometry=1, depth=2, single=4, restored=8)
    switch = np.array([route.get(k, 0) for k in d["route"]])
    same(locked["switch"], switch)
    cost = load(folder/"costs.json")["all"]
    for m, name in enumerate(NAMES):
        chosen = [base["M" if mask & m else "L"][i] for i, mask in enumerate(switch)]
        same(chosen, locked["votes"][:, m])
        use = [int(bool(m & b)) for b in (1, 2, 4, 8)]
        s = np.array([[58694,57194], [30572,29940], [35474,34646], [-236,-236]])
        # Independent MQ122 ledger totals computed before scores, including tool misses.
        c = cost[name]
        same([c["q4"], c["q8"]], [282350, 276274]-use @ s)
        same(c["inputs"], 1218-np.dot(use, [300,128,166,0]))
        same([c["depth_views"], c["detection_images"], c["detection_categories"],
              c["crop_poses"], c["frame_poses"]], [134*use[1], 74*use[3], 97*use[3], 40*use[3], 609])
    share, coef = independently(ok, delta)
    fixed, fmax = audit_pairs(report["fixed"], d, blocks, ok, delta, switch, 1)
    edges, emax = audit_pairs(report["exhaustive"], d, blocks, ok, delta, switch, 2)
    require(report["same_largest"] == (fmax == emax), "largest identity")
    ix = dict(all=ids >= 0, **{k: d["part"] == k for k in PARTS},
              unpaired=~np.isin(np.arange(len(y)), edges), drop_largest=~np.isin(d["prompt"], list(emax)))
    for key, mask in ix.items():
        t = report["single"][key]
        verify(t, ok[mask], share[mask], coef[mask])
        for k in ROUTES:
            on = mask & (d["route"] == k)
            cell = t["routes"][k]
            same(cell["n"], on.sum())
            same(cell["gain"], (delta[on] > 0).sum(0))
            same(cell["harm"], (delta[on] < 0).sum(0))
    breakdown = {}
    for k in ROUTES:
        mask = (d["route"] == k) & (d["part"] == "leg")
        on = mask & np.isin(np.arange(len(y)), fixed)
        breakdown[k] = dict(n=int(mask.sum()), on_fixed=int(on.sum()),
                            fixed_gains=(delta[on] > 0).sum(0).tolist(),
                            fixed_losses=(delta[on] < 0).sum(0).tolist(),
                            both_models_lost=int(((delta[mask] < 0).all(1)).sum()),
                            both_models_gained=int(((delta[mask] > 0).all(1)).sum()))
    result = dict(checked_votes=int(ok.size), fixed=len(fixed), exhaustive=len(edges),
                  fixed_prompts=len(set(d["prompt"][fixed[:, 0]])), prompts=len(blocks),
                  tables=16*(len(ix)+2*(len(PARTS)+2)), leg=breakdown,
                  cost_arms=len(cost), largest_shared=fmax == emax,
                  higher_order_terms_nonzero=0, interaction_mismatches=0)
    dump(out, result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "previous", "folder", "pin", "results", "sha", "out"):
        parser.add_argument(field, type=str if field in ("pin", "sha") else Path)
    main(**vars(parser.parse_args()))
