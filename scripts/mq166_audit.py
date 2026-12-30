"""Rebuild MQ166 using augmented least squares, then audit votes and counts.

python -B scripts/mq166_audit.py RUNS BLIND PIN REF REF_PIN SUMMARY NEW.json
Runs only after both seals and scoring. No new training or evaluation source.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import MODELS, load
from mq77_policy import require
from mq101_audit import answers
from mq150_data import run, same, array
from mq166_lock import frozen
from mq166_reference import reference
import mq166_score

N, TOL = 1000, 1e-12


def alternate_fit(x, tr, te, y):
    """Append one penalty row per nonconstant slope. No penalty on the bias."""
    active = np.ptp(x[tr], axis=0) > 0
    v = x[tr][:, active]
    a = (x[:, active]-v.mean(0))/np.sqrt(np.mean((v-v.mean(0))**2, axis=0))
    design = np.column_stack([np.ones(len(x)), a])
    penalty = np.eye(design.shape[1])[1:]
    operator = np.linalg.pinv(np.vstack([design[tr], penalty]))[:, :len(tr)]
    weights = operator @ y
    return design[te] @ weights, weights


def inspect(z, fit, votes, sims, reference_fit, y, stream, report):
    full, d = z["base"], z["d"]
    def strength(a):
        left, right = a.T
        return [np.abs(left+right)*.5, np.abs(left-right)*.5]
    x = np.stack(strength(z["mark"])+strength(z["direct"]), 1)
    branch = z["kind"] == "original"
    teacher = (z["h"] != 0) & np.isin(z["kind"], ["geometry", "depth"])
    pool = branch & (full != d)
    same(pool, z["test"])
    same(teacher & (z["a"] != d), z["teach"])
    rebuilt = {k: full.copy() for k in votes}
    rebuilt["all"][branch] = d[branch]
    margin = x[:, 2]-x[:, 0]
    take = pool & (margin > TOL)
    rebuilt["larger"][take] = d[take]
    fold_info, expected = [], 0.
    for f in range(4):
        tr = np.flatnonzero(teacher & (z["a"] != d) & (z["fold"] != f))
        te = np.flatnonzero(pool & (z["fold"] == f))
        same(tr, fit[f"tr_{f}"])
        same(te, fit[f"te_{f}"])
        t = full[tr]
        p = np.where(t == d[tr], 1, -1)
        human = np.where(y[tr] == d[tr], 1, -1)
        donor = fit[f"donor_{f}"]
        same(np.sort(donor, axis=1), np.tile(np.arange(len(tr)), (N, 1)))
        for k in ("fold", "kind"):
            same(z[k][tr][donor], np.tile(z[k][tr], (N, 1)))
        perm = np.where(t[donor] == d[tr][None, :], 1, -1)
        outcomes = np.column_stack([p, human, p[donor].T, perm.T])
        scores, beta = alternate_fit(x, tr, te, outcomes)
        simple, _ = alternate_fit(x[:, (0, 2)], tr, te, p)
        stored = np.vstack([fit[f"full_{f}_intercept"], fit[f"full_{f}_weights"]])
        np.testing.assert_allclose(stored, beta[:, [0, *range(2, 2+2*N)]], atol=1e-10)
        np.testing.assert_allclose(reference_fit[f"score_{f}"], scores[:, 1], atol=1e-10)
        np.testing.assert_allclose(fit[f"score_{f}"], scores[:, 0], atol=1e-10)
        np.testing.assert_allclose(fit[f"strength_{f}"], simple, atol=1e-10)
        same(sims["shuffle"][:, te], scores[:, 2:2+N].T > TOL)
        same(sims["side"][:, te], scores[:, 2+N:].T > TOL)
        k = int(sum(scores[:, 0] > TOL))
        rng = np.random.default_rng([20261230, stream, f, 1])
        same(rng.permuted(np.tile(np.arange(len(te)), (N, 1)), axis=1) < k, sims["uniform"][:, te])
        for key, s in dict(weak=scores[:, 0], supervised=scores[:, 1], level=simple,
                           prior=np.full(len(te), p.mean())).items():
            choose = te[s > TOL]
            rebuilt[key][choose] = d[choose]
        ranked = sorted(te, key=lambda i: -margin[i])[:k]
        rebuilt["quota"][ranked] = d[ranked]
        expected += k*(2*np.mean(d[te] == y[te])-1)
        fold_info.append(dict(train=len(tr), test=len(te), positive=int(sum(p > 0)),
                              max_score=float(scores[:, 0].max()), switched=k,
                              beta=beta[:, 0].tolist(), positive_gold=int(sum(human > 0)),
                              test_d=int(sum(y[te] == d[te]))))
    rebuilt["random"][sims["uniform"][0]] = d[sims["uniform"][0]]
    for key, value in rebuilt.items():
        same(value, votes[key])
    np.testing.assert_allclose(expected, report["simulations"]["uniform"]["exact"], atol=1e-12)
    for name, change in sims.items():
        mask = np.where(change, d[None, :], full[None, :]) == y
        net = mask.sum(1)-sum(full == y)
        previous = report["simulations"][name]
        np.testing.assert_allclose([np.mean(net), np.mean(change.sum(1))],
                                   [previous["net"]["mean"], previous["changes"]["mean"]])
        same(np.percentile(net, [2.5, 97.5]), previous["net"]["interval"])
    masks = dict(total=np.ones(len(y), bool), branch=branch, conflict=pool)
    for part in ("hand", "foot", "leg"):
        m = z["part"] == part
        masks[part], masks["branch_"+part], masks["conflict_"+part] = m, m & branch, m & pool
    for name, flag in (("negative", -1), ("positive", 1)):
        m = branch & (z["h"] == flag)
        masks["order_"+name], masks["hand_"+name] = m, m & (z["part"] == "hand")
    for f in range(4):
        masks["fold_"+str(f)] = pool & (z["fold"] == f)
    require(set(masks) == set(report["sections"]), "missing stratum")
    for k, take in masks.items():
        for name, value in rebuilt.items():
            old, new = full[take] == y[take], value[take] == y[take]
            counts = [sum(take), sum(new), sum(new != old), sum(new & ~old),
                      sum(~new & old), sum(new)-sum(old), sum(value[take] == 0)]
            item = report["sections"][k][name]
            same(counts, [item[a] for a in ("n", "correct", "changed", "fixed", "harmed", "net", "missing")])
    guided = pool & (rebuilt["weak"] != full)
    raw = pool & (rebuilt["larger"] != full)
    overlap = {}
    for k, subset in dict(both=guided & raw, weak_only=guided & ~raw,
                          larger_only=raw & ~guided, neither=pool & ~raw & ~guided).items():
        overlap[k] = dict(n=int(sum(subset)), direct_correct=int(sum(d[subset] == y[subset])))
    return dict(folds=fold_info, overlap=overlap, counts=len(masks)*len(votes), fits=4*(2*N+3))


def main(root, blind, pin, ref, ref_pin, summary, out):
    frozen(blind, pin)
    reference(ref, ref_pin, pin)
    data = load(summary)
    require(data["blind"] == pin and data["reference"] == ref_pin and
            data["scorer"] == digest(Path(mq166_score.__file__)), "report provenance")
    records, all_votes, conflicts = {}, {}, {}
    for j, m in enumerate(MODELS):
        z = array(blind/(m+".npz"))
        y, images = answers(run(root, "16_body"), z["ids"])
        require(set(z["sha"]) == images, "alignment")
        ref_fit = array(ref/(m+".npz"))
        votes = array(blind/(m+"_votes.npz"))
        votes["supervised"] = ref_fit["votes"]
        sims = array(blind/(m+"_sim.npz"))
        records[m] = inspect(z, array(blind/(m+"_fit.npz")), votes, sims,
                             ref_fit, y, j, data["models"][m])
        all_votes[m] = votes
        conflicts[m] = z["test"]
        records[m]["shared_on_own_conflicts"] = {}
        print(m, records[m]["overlap"])
    for key in all_votes["q4"]:
        missing = (all_votes["q4"][key] != y) & (all_votes["q8"][key] != y)
        same(sum(missing), data["shared"]["total"]["common_wrong"][key])
        for m in MODELS:
            records[m]["shared_on_own_conflicts"][key] = int(sum(missing & conflicts[m]))
    dump(out, dict(code=digest(Path(__file__)), summary=digest(summary), models=records))
    print("checked", sum(x["fits"] for x in records.values()), "fits and",
          sum(x["counts"] for x in records.values()), "method-by-slice counts")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "blind", "pin", "ref", "ref_pin", "summary", "out"):
        cli.add_argument(k, type=str if k.endswith("pin") else Path)
    main(**vars(cli.parse_args()))
