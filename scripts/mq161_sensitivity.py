"""Post-hoc, fixed-branch MQ161 readout controls and disjoint compositions.

python -B scripts/mq161_sensitivity.py RUNS FIT158 MQ160 BLIND PIN MAIN NEW_DIR
The two original branches never vote on a common question. No tuning or training.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq158_replay import sealed
from mq158_score import Interval
from mq160_score import labels
from mq161_evidence import same, PRIOR, FIT, MODELS, run
from mq161_lock import signature
from mq161_score import contrast

OLD = ["8000228041c3ee45257a3b96ca051f1d63ae23e25f33470230b888f558957e4b","35b11fee3ba8b8f392d27ff1672df13a28876a17a2b069e98a8647696ee9dcd9"]
EARLY = ("majority", "late_text", "late_noimg", "late", "native", "ensemble")
REVIEW = ("body_raw", "confidence", "axis_X_raw", "native_raw", "P_raw")


def join(base, first, second, offer, take):
    """Require that each branch only edits its own rows."""
    require(all(v.shape == base.shape for v in (first, second, offer, take))
            and not (first & second).any() and not (take & ~second).any(), "scope overlap")
    require(np.isin(base, (-1, 1)).all() and np.isin(offer, (-1, 1)).all(), "invalid answers")
    return np.where(take, offer, base)


def freeze(root, prior, old, folder, pin, out):
    require(seal(folder, pin)["code"] == signature(), "MQ161")
    d = array(folder/"observations.npz")
    direct, marked = [d["kind"] == k for k in ("direct", "original")]
    require(direct.sum() == 58 and marked.sum() == 223, "immutable branches")
    sealed(prior, PRIOR)
    train = load(root/"fit/seal.json", FIT)
    out.mkdir()
    zeros = {}
    for j, (m, title) in enumerate(MODELS.items()):
        path = root/"fit"/(title+".margins.npz")
        require(digest(path) == train["files"][path.name], "MQ16")
        bank = array(path)
        heads = array(prior/(m+".npz"))
        require(len(heads) == 18, "head count")
        heads.update({"old_"+k: bank[k] for k in EARLY})
        a, ids = d["base"][:, j], d["ids"]
        prior_rows = load(old/m/"seal.json", OLD[j])
        path = old/m/"actions.npz"
        require(digest(path) == prior_rows["actions"], "MQ160 actions")
        z = array(path)
        same(z["ids"], ids[marked])
        same(z["base"], a[marked])
        same(z["offer"], sign(d[m+"_multi2"][marked]))
        result, zeros[m] = {}, {}
        for k, x in heads.items():
            s = sign(x[ids])
            result[k] = np.where(direct & (s != 0), s, a)
            zeros[m][k] = int((direct & (s == 0)).sum())
        same(result["multi2"], array(folder/(m+".npz"))["direct"])
        offer = a.copy()
        offer[marked] = z["offer"]
        for k in (*REVIEW, "all"):
            active = np.zeros_like(marked)
            active[marked] = z["pool"] if k == "all" else z["natural_"+k]
            old_only = join(a, direct, marked, offer, active)
            combo = join(result["multi2"], direct, marked, offer, active)
            same(combo != a, (old_only != a) | (result["multi2"] != a))
            result["previous_"+k], result["combined_"+k] = old_only, combo
        np.savez(out/(m+".npz"), **result)
    dump(out/"zeros.json", zeros)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), inputs=pin, old=OLD,
                                files={p.name: digest(p) for p in out.iterdir()}))
    return digest(out/"seal.json")


def evaluate(runs, fit, old, folder, pin, main, out):
    root = run(runs, "16_body")
    key = freeze(root, fit, old, folder, pin, out)
    require(seal(out, key)["inputs"] == pin, "post-hoc seal")
    d = array(folder/"observations.npz")
    direct = d["kind"] == "direct"
    y = labels(root, d["ids"])
    ci, local = Interval(d["group"]), Interval(d["group"][direct])
    previous = load(main)
    require(previous["seal"] == pin, "parent report")
    zeros = load(out/"zeros.json")
    report = dict(post_hoc=True, archive=key, main=digest(main), models={}, ties=zeros,
                  n=int(direct.sum()), right=int((direct & (y > 0)).sum()))
    hits = []
    for j, m in enumerate(MODELS):
        base = d["base"][:, j] == y
        bank = array(out/(m+".npz"))
        h = {k: v == y for k, v in bank.items()}
        h["full"] = base
        hits.append(h)
        total, sub = {}, {}
        for k, hit in h.items():
            delta = hit.astype(int)-base.astype(int)
            item = contrast(ci, hit, base)
            if k.startswith(("combined_", "previous_")):
                item["vs_combined_body"] = contrast(ci, hit, h["combined_body_raw"])
                total[k] = item
            else:
                same(hit[~direct], base[~direct])
                detail = contrast(local, hit[direct], base[direct])
                detail["by_fold"] = [int(delta[d["fold"] == f].sum()) for f in range(4)]
                detail["balanced"] = float(np.mean([hit[direct & (y == v)].mean() for v in (-1, 1)]))
                detail["by_part"] = {p: int(delta[d["part"] == p].sum()) for p in ("hand", "foot", "leg")}
                detail["vs_multi2"] = contrast(local, hit[direct], h["multi2"][direct])
                group_d = [int(delta[d["group"] != g].sum()) for g in set(d["group"][direct])]
                detail["leave_one_group"] = [min(group_d), max(group_d)]
                sub[k] = detail
        require(total["previous_body_raw"]["correct"] == (494, 497)[j] and
                sub["multi2"]["net"] == previous["models"][m]["policies"]["direct"]["net"],
                "reference totals")
        for k in (*REVIEW, "all"):
            for field in ("net", "fixed", "harmed"):
                require(total["combined_"+k][field] == total["previous_"+k][field]+sub["multi2"][field],
                        "overlap")
        report["models"][m] = dict(direct=sub, total=total)
        print(m, "readouts", {k: t["net"] for k, t in sub.items()})
        print(m, "combined", {k: t["correct"] for k, t in total.items() if k.startswith("combined")})
    report["both_wrong"] = {k: int((~x & ~hits[1][k]).sum()) for k, x in hits[0].items()}
    dump(out.parent/(out.name+".json"), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "fit", "old", "folder", "pin", "main", "out"):
        p.add_argument(name, type=str if name == "pin" else Path)
    evaluate(**vars(p.parse_args()))
