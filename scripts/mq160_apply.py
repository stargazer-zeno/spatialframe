"""Apply frozen MQ158 kernels and MQ159 gates to an MQ160 feature seal.

python -B scripts/mq160_apply.py TRAIN16 FULL COLOR FIT158 PIN158 FIT159 PIN159 PLAN PLAN_PIN MODEL EXTRACT PIN NEW_OUT
No answer labels are used. The final scoring step takes a separate seal.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import checked, digest, dump
from mq16_fit import load, require
from mq158_fit import MODELS, ORDER
from mq158_replay import sealed
from mq159_data import COLOR, HEADS, validate_colors
from mq159_gate import features, POLICIES
from mq159_replay import verified
from mq160_plan import select
from mq160_extract import similarity
from mq160_kernel import archive, scores, READS
from mq160_decisions import MAIN, CONTROLS, frozen, variants, sign, policies, permuted


def signature():
    path = Path(__file__).resolve()
    return {p.name: digest(p) for p in (path, path.with_name("mq160_decisions.py"),
            path.with_name("mq160_kernel.py"), path.with_name("mq160_plan.py"),
            path.with_name("mq160_extract.py"), path.parents[1]/"reports/mq160_roll/protocol.md")}


def capture(extract, key, model, plan_pin, ref, revision):
    require(digest(extract/"seal.json") == key, "capture seal")
    meta = load(extract/"seal.json")
    require(meta["model"] == MODELS[model] and meta["plan"] == plan_pin
            and meta["code"] == signature()["mq160_extract.py"]
            and meta["order"] == list(ORDER) and meta["revision"] == revision["revision"]
            and meta["depth"] == revision["depth"], "capture identity")
    names = {"turned.npy", "calibration.npy", "usage.npy", "calibration.json"}
    require(meta["files"].keys() == names, "incomplete capture")
    for k in names:
        require(digest(extract/k) == meta["files"][k], k)
    cal = np.load(extract/"calibration.npy")
    stats = similarity(ref, cal)
    require(stats["min_cos"] >= .95 and stats["median_cos"] >= .99, "calibration")
    turned = np.load(extract/"turned.npy")
    usage = np.load(extract/"usage.npy")
    require(turned.shape == (4, 223, ref.shape[-1]) and turned.dtype == np.float16
            and np.isfinite(turned).all() and usage.shape == (2, 4, 223, 5), "turn array")
    require((usage[1] > 0).all() and (usage[0, :, 8:] == 0).all()
            and (usage[:, :1] == usage).all(), "usage coverage")
    np.testing.assert_array_equal(usage[0, :, :8], usage[1, :, :8][:, :, [0, 1, 2, 4, 3]])
    detail = dict(calibration=stats, visual_tokens=int(usage[1, :, :, 0].sum()),
                  tokens=int(usage[1, :, :, 1].sum()), elapsed=meta["elapsed"],
                  slept=meta["slept"], peak_bytes=meta["peak_bytes"], shared=meta["shared"],
                  model=meta["model"], revision=meta["revision"], depth=meta["depth"])
    return cal, turned, detail


def project(folds, ids, m, bank, views, turned, cal):
    """Evaluate a held-out rectangular kernel with the old dual coefficients."""
    from_old = {k: np.full(len(ids), np.nan) for k in READS}
    new = {k: np.full(len(ids), np.nan) for k in READS}
    replay = {k: np.full(8, np.nan) for k in READS}
    for f in range(4):
        ix = folds[ids] == f
        tr = folds != f
        require(tr.sum() == 804 and not tr[ids[ix]].any(), "training set")
        query = np.concatenate([views[:, ids[ix]], turned[:, ix], cal[:, ix[:8]]], axis=1)
        with np.load(bank/f"{m}.{f}.npz") as w:
            projected = scores(views[:, tr], query, w)
        n = int(ix.sum())
        for name, v in projected.items():
            from_old[name][ix], new[name][ix], replay[name][ix[:8]] = np.split(v, [n, 2*n])
    with np.load(bank/(m+".npz")) as z:
        original = {k: z[k][ids] for k in HEADS}
    drift = {}
    for k in READS:
        np.testing.assert_allclose(from_old[k], original[k], rtol=0, atol=1e-8)
        np.testing.assert_array_equal(sign(from_old[k]), sign(original[k]))
        drift[k] = dict(max_abs=float(abs(replay[k]-original[k][:8]).max()),
                        changed=int((sign(replay[k]) != sign(original[k][:8])).sum()))
    return original, new, drift


def apply(root, full, colors, prior, pin, fit, fit_pin, plan, plan_pin, model, extract, key, out):
    before = signature()
    require(digest(plan) == plan_pin and load(plan) == select(root, full), "changed cohort")
    job = load(plan)
    ids, fold, donor = (np.array(job[k]) for k in ("ids", "folds", "donor"))
    info = sealed(prior, pin)
    meta = verified(fit, fit_pin, pin)
    require(meta["models"] == info["inputs"], "backbone inventory")
    require(digest(colors/"seal.json") == COLOR, "color archive")
    for k in ("meta.npz", model+"_mirror.npz"):
        require(digest(colors/k) == load(colors/"seal.json")["files"][k], "observations")
    with np.load(full/"mirror.npz") as z, np.load(colors/"meta.npz") as a:
        active = np.isin(z["ids"], ids)
        np.testing.assert_array_equal(z["ids"][active], ids)
        ix = np.argsort(a["ids"])[active]
        np.testing.assert_array_equal(a["ids"][ix], ids)
        base = z["Full"][active, list(MODELS).index(model)]
    h = np.array([r["order"] for r in load(full/"routes.json")])[active]
    with np.load(colors/(model+"_mirror.npz")) as z:
        pair = validate_colors(z["screen"][ix], z["h"][ix], h, base)
    views, _ = archive(root, model)
    cal, turned, detail = capture(extract, key, model, plan_pin, views[:, ids[:8]],
                                  info["inputs"][model])
    folds = np.array([r["fold"] for r in checked(root/"plan", "index.jsonl", "seal.json")])
    original, new, drift = project(folds, ids, model, prior, views, turned, cal)
    offer, pool, design = features(pair, np.column_stack([original[k] for k in HEADS]))
    require(pool.sum() == 73 and np.array_equal(pool, base != offer), "frozen candidates")
    states, ref = [], np.zeros((len(ids), len(POLICIES)), bool)
    for f in range(4):
        states.append(load(fit/f"{model}.{f}.json")["states"])
        with np.load(fit/f"{model}.{f}.npz") as z:
            ref[fold == f] = z["action"]
    common = design["confidence"]
    values, defined, natural, forced, prob, quotas = policies(
        original, new, states, fold, common, offer, pool, active, ref[:, POLICIES.index("body")])
    for k in (*MAIN, *CONTROLS, "confidence"):
        tag = k+"_raw" if k != "confidence" else k
        np.testing.assert_array_equal(natural[tag], ref[:, POLICIES.index(k)])
    extra = {}
    for k in MAIN:
        v = variants(original[k], new[k])
        for name in ("raw", "plus", "minus"):
            fake = permuted(v[name], donor)
            pred = frozen(states, fold, common, offer, k, fake)
            extra[k+"_"+name] = pool & (sign(fake) != 0) & (pred > 0)
    out.mkdir()
    arrays = dict(offer=offer, base=base, pool=pool, prob=prob, ids=ids)
    for prefix, fields in (("orig", original), ("turn", new), ("gate", values),
                           ("valid", defined), ("natural", natural), ("forced", forced),
                           ("permuted", extra)):
        arrays.update({prefix+"_"+k: a for k, a in fields.items()})
    np.savez(out/"actions.npz", **arrays)
    require(before == signature(), "code changed during run")
    dump(out/"seal.json", dict(model=model, code=before, fit=fit_pin, prior=pin, plan=plan_pin,
                               extract=key, detail=detail, drift=drift, policies=list(values),
                               quotas=quotas, actions=digest(out/"actions.npz")))
    print(model, "held-out calibration", drift, "quota", quotas, flush=True)
    print("sealed", digest(out/"seal.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "full", "colors", "prior", "pin", "fit", "fit_pin", "plan",
                  "plan_pin", "model", "extract", "key", "out"):
        parser.add_argument(field, type=str if field.endswith("pin") or field in ("model", "key") else Path)
    apply(**vars(parser.parse_args()))
