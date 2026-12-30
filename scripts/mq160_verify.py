"""Independent MQ160 numeric verification, before scoring any original answers.

python -B scripts/mq160_verify.py TRAIN16 PLAN PLAN_PIN COLOR FIT158 FIT159 MODEL CAPTURE ACTIONS KEY OUT
Uses full square kernels and direct gate equations, not mq160_kernel.cross.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import checked, digest, dump
from mq16_fit import load, require
from mq158_replay import gram_cache, matrices, sealed
from mq159_replay import verified
from mq159_data import COLOR
from mq160_kernel import archive, READS
from mq160_score import actions
from mq160_decisions import sign, TOL


def gate(state, common, proposal, support):
    cols = common if support is None else [*common, proposal*support]
    require(len(cols) == len(state["weight"]), "width")
    return sum((col-mu)*w/sd for col, mu, sd, w in zip(
        cols, state["mu"], state["scale"], state["weight"], strict=True)) + state["intercept"]


def verify(root, plan, plan_pin, colors, prior, fit, model, extract, output, key, out):
    require(digest(plan) == plan_pin and digest(colors/"seal.json") == COLOR, "inputs")
    job = load(plan)
    meta, z = actions(output, key, model, job, plan_pin)
    sealed(prior, meta["prior"])
    verified(fit, meta["fit"], meta["prior"])
    require(meta["extract"] == digest(extract/"seal.json"), "state seal")
    for k in ("turned.npy", "calibration.npy"):
        require(digest(extract/k) == load(extract/"seal.json")["files"][k], "view")
    for k in ("meta.npz", model+"_mirror.npz"):
        require(digest(colors/k) == load(colors/"seal.json")["files"][k], "baseline")
    ix = np.array(job["ids"])
    folds = np.array([r["fold"] for r in checked(root/"plan", "index.jsonl", "seal.json")])
    np.testing.assert_array_equal(folds[ix], job["folds"])
    with np.load(colors/"meta.npz") as m:
        lut = {i: pos for pos, i in enumerate(m["ids"])}
    with np.load(colors/(model+"_mirror.npz")) as m:
        rows = [lut[i] for i in ix]
        c = m["screen"][rows]*m["h"][rows, None]
    np.testing.assert_array_equal(sign(c.mean(1)), z["base"])
    hist, _ = archive(root, model)
    turn, cal = (np.load(extract/k) for k in ("turned.npy", "calibration.npy"))
    diff, delta, edits = 0., 0., 0
    calibration = {k: 0 for k in ("body", "P", "axis_X", "native", "split2", "confidence")}
    for f in range(4):
        used = folds[ix] == f
        first = used[:8]
        n = int(used.sum())
        x = np.concatenate((hist[:, folds != f], turn[:, used], cal[:, first]), axis=1).astype(float)
        gram = matrices(gram_cache(x), np.arange(x.shape[1]) < 804)
        replayed = {}
        with np.load(prior/f"{model}.{f}.npz") as w:
            for k in READS:
                score = gram[k][804:, :804]@w[k][:-1]+w[k][-1]
                diff = max(diff, float(abs(score[:n]-z["turn_"+k][used]).max()))
                np.testing.assert_array_equal(sign(score[:n]), sign(z["turn_"+k][used]))
                replayed[k] = score[n:]
        states = load(fit/f"{model}.{f}.json")["states"]
        u, v = c[used].T
        propose = z["offer"][used]
        conflict = z["pool"][used]
        common = [abs(z["orig_multi2"][used]), abs(u+v)/2, abs(u-v)/2]
        for policy in meta["policies"]:
            name, _, tag = policy.partition("_")
            if name == "axis":
                name, tag = "axis_X", tag[2:]
            col = None
            if tag:
                orig, r = z["orig_"+name][used], z["turn_"+name][used]
                col = dict(raw=orig, half=orig*.5, plus=(orig+r)*.5, minus=(orig-r)*.5,
                           turn=r, mean=(orig+r)*.5, plus_sign=abs(orig)*sign((orig+r)*.5),
                           minus_sign=abs(orig)*sign((orig-r)*.5))[tag]
            estimate = gate(states[name], common, propose, col)
            valid = np.ones(n, bool) if col is None else abs(col) > TOL
            decision = valid & conflict & (estimate > 0)
            delta = max(delta, float(abs(estimate-z["gate_"+policy][used]).max()))
            np.testing.assert_array_equal(decision, z["natural_"+policy][used])
            edits += n
        # Fresh calibration uses re-extracted B and re-extracted support together.
        if first.any():
            u, v = c[:8][first].T
            prop = sign(replayed["multi2"])
            terms = [abs(replayed["multi2"]), abs(u+v)/2, abs(u-v)/2]
            conflict = prop*(u+v) < 0
            for k in calibration:
                val = replayed.get(k)
                score = gate(states[k], terms, prop, val)
                chosen = conflict & (score > 0)
                if val is not None:
                    chosen &= sign(val) != 0
                tag = "natural_"+k+("_raw" if val is not None else "")
                calibration[k] += int((chosen != z[tag][:8][first]).sum())
    require(diff < 1e-8 and delta < 1e-8, "independent disagreement")
    stats = dict(model=model, actions=key, n=len(ix), margins=len(ix)*len(READS),
                 decisions=edits, kernel_max_error=diff, gate_max_error=delta,
                 calibration_action_changes=calibration)
    dump(out, stats)
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "plan", "plan_pin", "colors", "prior", "fit", "model",
                "extract", "output", "key", "out"):
        parser.add_argument(arg, type=str if arg in ("plan_pin", "model", "key") else Path)
    verify(**vars(parser.parse_args()))
