"""Recount MQ134 from raw person boxes, scalar joints and original training prompts.

python -B scripts/mq134_audit.py MQ16 MQ33 MQ66 MQ122 MQ132 MQ133 RUN PIN RESULT SHA NEW
Verify all new votes and bills. Write aggregate coverage and joint changes only.
"""
import argparse
from collections import Counter
from math import dist, hypot, comb
from pathlib import Path

import numpy as np

from mq8_data import dump, read
from mq30_data import plan
from mq61_score import array
from mq72_agent import parse, RULES
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import answers
from mq105_prepare import SOURCES
from mq123_frozen import TABLE
from mq124_audit import scalar
from mq132_audit import reconstruct
from mq133_lock import read_locked
from mq134_select import REC
from mq134_lock import LAST
from mq134_score import sealed, masks, CONTRASTS

same = np.testing.assert_array_equal


def verify_panel(t, hit, questions=None):
    require(t["n"] == len(hit["M"]), "panel size")
    if not t["n"]:
        return
    def avg(v):
        if questions is None:
            return v.mean(0)
        return np.mean([v[questions == k].mean(0) for k in set(questions)], 0)
    for k, ok in hit.items():
        row = t["scores"][k]
        same(row["correct"], ok.sum(0))
        same(row["joint_failure"], (~ok).all(1).sum())
        np.testing.assert_allclose(row["pct"], 100*avg(ok), rtol=0, atol=0.000051)
    for name in CONTRASTS:
        a, b = [hit[k] for k in name.split("-")]
        ref = t["comparisons"][name]
        same(ref["gain"], (a & ~b).sum(0))
        same(ref["harm"], (b & ~a).sum(0))
        same(ref["net"], a.sum(0)-b.sum(0))
        same(ref["new_joint_failure"], ((~a).all(1) & b.any(1)).sum())
        same(ref["repaired_joint_failure"], ((~b).all(1) & a.any(1)).sum())


def check_link(frame, crop, size, part):
    valid = lambda p: p[2] >= .5 and 0 <= p[0] < size[0] and 0 <= p[1] < size[1]
    ix = range(13, 17) if part == "leg" else range(17, 23)
    close = far = ties = missing = moved = 0
    for i in ix:
        if not valid(frame[i]):
            continue
        peer = (27 if i < 15 else 31)-i if part == "leg" else (i+3 if i < 20 else i-3)
        if not valid(crop[i]) or not valid(crop[peer]):
            missing += 1
        else:
            a, b = [dist(frame[i][:2], crop[x][:2]) for x in [i, peer]]
            close += a < b
            far += b < a
            ties += a == b
            moved += a > hypot(*size)*.05
    return [close, far, ties, missing, moved]


def recount(d, public, lower):
    seal(lower/"data", SOURCES["lower"])
    data, diag = [read(lower/"data"/(k+".jsonl")) for k in ("raw", "diagnostics")]
    keyed = {r["sha"]: (r, t["selection"]["question"]["index"]) for r, t in zip(data, diag, strict=True)}
    alt = np.zeros(len(d["ids"]), int)
    ext = np.zeros((len(alt), 3), int)
    allowed = np.zeros(len(alt), bool)
    for n in np.flatnonzero(d["eligible"]):
        item = public[d["ids"][n]]
        raw, j = keyed[item["sha"]]
        points, size = raw["joints"], raw["boxes"][0][2:]
        code, part = parse(item["question"]), d["part"][n]
        require(not scalar(points[0], size, part, code)[0], "prior support")
        ext[n] = [1, len(raw["det"]), int(j is not None)]
        allowed[n] = code in RULES
        if j is not None:
            same(j, d["index"][n])
            alt[n] = scalar(points[j], size, part, code)[0]
            same(check_link(points[0], points[j], size, part), d["landmarks"][n])
    same(alt, d["vote"])
    same(allowed, d["allowed"])
    return alt, ext, allowed


def sign_check(hit, group):
    """Two-sided sign test on discordant independent groups, one vote per group."""
    delta = hit["G"].astype(int)-hit["M"]
    same(delta[:, 0], delta[:, 1])
    counts = np.array([delta[group == g, 0].sum() for g in set(group)])
    n = int(sum(counts != 0))
    minority = min(sum(counts < 0), sum(counts > 0))
    tail = min(1., 2*sum(comb(n, k) for k in range(minority+1))/(2**n))
    return dict(nonzero_groups=n, positive=int(sum(counts > 0)), two_sided_p=tail)


def main(source, lower, rec, fee, prior, last, root, pin, result, sha, out):
    report = load(result, sha)
    d, pred, _ = sealed(prior, root, pin)
    charges = array(root/"blind/charges.npz")
    public, idx, _, _ = plan(source)
    alt, ext, allowed = recount(d, public, lower)
    seal(rec/"predictions", REC)
    old = array(rec/"predictions/masks.npz")
    ctrl = {a: np.stack([array(rec/"predictions"/(k+".npz"))[a] for k in ("q4", "q8")], 1)
            for a in ("D", "Q")}
    pos = dict(zip(old["ids"], range(len(old["ids"]))))
    rows = {r["i"]: r for r in load(fee/"tokenwork/table.json", TABLE)["rows"]}
    _, baseline = read_locked(prior, last/"blind", LAST)
    base, basefee = baseline["votes"][:, -1], baseline["fees"][:, -1]
    checks = 0
    for key, book in charges.items():
        arm = "G" if key == "G_all_requests" else key
        for n, i in enumerate(d["ids"]):
            vote, bill = base[n], basefee[n].copy()
            if d["eligible"][n]:
                request = key in ("Q", "G_all_requests") or (key != "D" and
                          (d["route"][n] != "single" or (key not in ("M", "B") and allowed[n])))
                bill[5:] = ext[n] if request else 0
                if key in ("D", "Q") or (key in ("Qm", "Dm") and alt[n]):
                    vote = ctrl[key[0]][pos[i]]
                    kind = "restored" if key[0] == "Q" and old["g"][pos[i]] else "direct"
                    entry = rows[i]["costs"][kind]
                    bill[:3] = [2, sum(entry["q4"]), sum(entry["q8"])]
                elif arm in ("G", "B", "C") and request and alt[n]:
                    if arm != "C" or (d["target"][n] == "same" and d["torso"][n] == "clear"):
                        vote, bill[:3] = [alt[n]]*2, 0
            same(vote, pred[arm][n])
            same(bill, book[n])
            checks += 1
    y, photos = answers(source, d["ids"])
    require(photos == set(d["sha"]), "image set")
    hit = {k: v == y[:, None] for k, v in pred.items()}
    for name, take in masks(d).items():
        verify_panel(report["single"][name], {k: a[take] for k, a in hit.items()})
    q = [(public[i]["question"], tuple(public[i]["options"])) for i in d["ids"]]
    groups = reconstruct(q, [idx[i]["group"] for i in d["ids"]], y, [True]*len(q))
    for key, col in (("fixed", 1), ("exhaustive", 2)):
        a, b = np.array([r for block in groups for r in block[col]]).T
        for k, m in dict(all=a >= 0, leg=d["part"][a] == "leg", foot=d["part"][a] == "foot",
                         eligible=d["eligible"][a] | d["eligible"][b], active=(alt[a]!=0) | (alt[b]!=0)).items():
            t = report[key][k]
            both = {u: x[a[m]] & x[b[m]] for u, x in hit.items()}
            verify_panel(t, both, d["prompt"][a[m]] if col == 2 else None)
            if t["n"]:
                for u, x in hit.items():
                    same(t["scores"][u]["repeated"], (x[a[m]] ^ x[b[m]]).sum(0))
                    same(t["scores"][u]["reversed"], (~(x[a[m]] | x[b[m]])).sum(0))
    changed = (pred["G"] != base).any(1)
    details = {k: dict(Counter(d[k][changed])) for k in ("part", "code", "base", "route", "target", "torso")}
    dump(out, dict(rows=len(y), checked_charges=checks, checked_votes=2*len(y)*len(pred),
                   changed_images=int(changed.sum()), changed_by=details,
                   checked_person_poses=int(ext[:, 2].sum()), group_sign=sign_check(hit, d["group"])))
    print(load(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "lower", "rec", "fee", "prior", "last", "root", "pin", "result", "sha", "out"):
        parser.add_argument(k, type=str if k in ("pin", "sha") else Path)
    main(**vars(parser.parse_args()))
