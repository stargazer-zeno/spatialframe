"""Independent MQ59 recomputation of wrist, word and grouped comparisons.

python -B scripts/mq59_verify.py MQ57 MQ58 INPUTS Q4_RUN Q8_RUN SCORE NEW.json
Checks the frozen MQ58 references and reconstructs the new arms without their map.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import read, dump, digest
from mq16_fit import load, require
from mq23_transfer import verify


def recover(old, prior, jobs):
    rows = load(old/"pose/joints.json")
    flips = load(prior/"geometry/flipped.json")
    refs = load(prior/"geometry/inputs.json")
    answers = {}
    for i, (p, f, r) in enumerate(zip(rows, flips, refs, strict=True)):
        wrists = np.array(p["joints"][9:11])
        valid = ((wrists[:, 2] >= .5) & (wrists[:, :2] >= 0).all(1)
                 & (wrists[:, :2] < r["size"]).all(1))
        if valid.sum() != 1:
            continue
        a = int(valid.argmax())
        points = wrists[:, :2].copy()
        alt = points.copy()
        x, y = f[9+a][:2]
        alt[1-a] = [r["size"][0]-1-x, y]
        start = 4*len(answers)
        for offset, pair in enumerate((points, alt)):
            job = jobs[start+offset]
            require(job["kind"] == "pair" and job["i"] == i and job["sha"] == r["sha"], "request")
            np.testing.assert_array_equal(job["points"], pair[pair[:, 0].argsort()])
        single, negative = jobs[start+2:start+4]
        require(single["i"] == negative["i"] == i and not negative["points"] and
                single["kind"] == "one" and negative["kind"] == "none", "single")
        np.testing.assert_array_equal(single["points"], [points[a]])
        answers[i] = (a, start, points, alt)
    require(len(answers) == 26 and len(jobs) == 104, "coverage")
    return answers


def grouped(data, masks, expected, names):
    checks = 0
    for part, mask in masks.items():
        classes = sorted(set(names[mask]))
        idx = np.random.default_rng(20261226).choice(len(classes), (10000, len(classes)))
        den = np.array([sum(mask & (names == g)) for g in classes])[idx].sum(1)
        for k, gap in expected.items():
            a, b = k.split("-")
            val = data[a]-data[b]
            sums = np.array([val[mask & (names == g)].sum() for g in classes])
            pct = sums[idx].sum(1)/den*100
            v = gap[part]
            require(v["positive"] == sum(val[mask] == 1) and v["negative"] == sum(val[mask] == -1),
                    "discordant pairs")
            np.testing.assert_allclose(np.quantile(pct, [.025, .975]), v["ci"], atol=1e-10, rtol=0)
            checks += 1
    return checks


def check(k, folder, old, prior, score, answers, expected):
    orig = load(prior/"score"/(k+".json"))
    truth = load(old/"score"/(k+".json"))
    points = load(old/"blind/views.json")
    data = load(score/(k+".json"))
    z = np.array([s["scores"] for s in read(folder/"scores.jsonl")])
    h = np.load(folder/"states.npy", allow_pickle=False).astype(float)
    w = np.load(folder/"projection.npy", allow_pickle=False).astype(float)
    err = float(np.abs(h @ w.T-z).max())
    require(z.shape == (104, 2, 10) and err < .001, "projection error")
    prob = np.exp(z-z.max(axis=-1, keepdims=True))
    hit = {a: [] for a in expected["stats"]}
    for i, (y, r, baseline) in enumerate(zip(truth, data, orig, strict=True)):
        preds = {a: baseline["R"]["answer"] for a in hit}
        if i in answers:
            a, start, raw, mirrored = answers[i]
            preds.update(A=a, O=1-a, U=baseline["U"]["answer"], C=baseline["C"]["answer"])
            gold = np.array(points[i]["points"])[[y["left"], 1-y["left"]]]
            for offset, (method, p) in enumerate((("W", raw), ("M", mirrored))):
                v = prob[start+offset]
                ratio = v[:, 8:10].sum(1)/v[:, 6:8].sum(1)
                d = np.log(ratio[0]/ratio[1])
                preds[method] = -1 if abs(d) <= 2e-12 else int(p[:, 0].argsort()[int(d > 0)])
                cost = np.linalg.norm(gold[None, :, :]-p[:, None, :], axis=2)
                margin = np.trace(cost[:, ::-1])-np.trace(cost)
                identity = margin > 1e-12
                matches = cost if identity else cost[:, ::-1]
                close = abs(margin) > 1e-12 and 2*max(matches.diagonal()) < np.linalg.norm(gold[0]-gold[1])
                require(identity == r[method]["identity_ok"] and close == r[method]["located"], "assignment")
            for offset, method in enumerate(("S", "Z"), 2):
                v = prob[start+offset]
                yes = v[0, 0]*v[1, 1]
                no = v[0, 1]*v[1, 0]
                preds[method] = -1 if abs(np.log(yes/no)) <= 2e-12 else a if yes > no else 1-a
        for method, pred in preds.items():
            require(pred == r[method]["answer"], "prediction")
            hit[method].append(int(pred == y["side"]))
    hit = {n: np.array(a) for n, a in hit.items()}
    mask = np.array([i in answers for i in range(len(data))])
    for method, h in hit.items():
        m = expected["stats"][method]
        require(h.sum() == m["correct"] and h[mask].sum() == m["subset"], "totals")
    n = grouped(hit, dict(single=mask, all=np.ones(len(mask), bool)), expected["gaps"],
                np.array([v["noun"] for v in truth]))
    return dict(answers=len(hit)*len(data), new_votes=len(z), intervals=n, max_error=err)


def run(old, prior, inputs, q4, q8, score, out):
    meta = load(score/"seal.json")
    verify(score, meta["files"])
    folders = dict(q4=q4, q8=q8)
    require(meta["source"] == {k: digest(f/"seal.json") for k, f in folders.items()}, "model seals")
    answers = recover(old, prior, load(inputs/"jobs.json"))
    exp = load(score/"results.json")["models"]
    result = {k: check(k, f, old, prior, score, answers, exp[k]) for k, f in folders.items()}
    print(result)
    dump(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "prior", "inputs", "q4", "q8", "score", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
