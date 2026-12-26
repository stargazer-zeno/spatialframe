"""Independently recompute MQ60 decisions from RTMW joints and projected state checks."""
import argparse
import json
from pathlib import Path
import tarfile

import numpy as np
from mq8_data import read, dump, digest
from mq16_fit import load, require
from mq23_join import MEMBER, PINS
from mq23_transfer import verify


def labels(hake, panel, truth):
    verify(hake, {k: v for k, v in PINS.items() if not k.startswith("halpe")})
    with tarfile.open(hake/"hico-det-instance-level.tar.gz") as src:
        examples = json.load(src.extractfile(MEMBER))
    vocab = {int(k): n for line in (hake/"hico_hoi_list.txt").read_text().splitlines()
             if line.strip() for k, n, v in [line.split()] if v == "hold"}
    for r, g in zip(panel, truth, strict=True):
        sides = set()
        for label in examples[Path(r["path"]).name]["labels"]:
            if vocab.get(label["hoi_id"]) != r["name"] or label["human_bbox"] != r["person"]:
                continue
            actions = [a for a in label.get("action_labels", []) if a["human_part"] in (6, 9)]
            ids = {a["human_part"] for a in actions if a["partstate"] == 0}
            if len(ids) == 1 and not any(a["partstate"] == 23 for a in actions):
                sides.add(0 if 9 in ids else 1)
        require(sides == {g["side"]} and r["sha"] == g["sha"], "raw hold label")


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


def check(folder, root, panel, truth, data, expected):
    verify(folder, load(folder/"seal.json")["files"])
    z = np.array([s["scores"] for s in read(folder/"scores.jsonl")])
    h = np.load(folder/"states.npy", allow_pickle=False).astype(float)
    w = np.load(folder/"projection.npy", allow_pickle=False).astype(float)
    err = float(np.abs(h @ w.T-z).max())
    require(z.shape == (432, 2, 10) and err < .001, "projection error")
    prob = np.exp(z-z.max(axis=-1, keepdims=True))
    jobs, pose = load(root/"pose/jobs.json"), load(root/"pose/joints.json")
    hit = {a: [] for a in ("D", "R", "W", "A", "B")}
    mask = []
    j = 0
    for i, (p, r, g, a) in enumerate(zip(pose, panel, truth, data, strict=True)):
        arms = np.asarray(p["joints"][9:11])
        within = (arms[:, :2] >= 0).all(1) & (arms[:, :2] < r["size"]).all(1)
        valid = within & (arms[:, 2] >= .5)
        n = int(valid.sum())
        mask.append(n == 1)
        require(jobs[j]["sha"] == r["sha"] and jobs[j]["i"] == i and not jobs[j]["points"], "direct")
        v = prob[j]
        d = np.log(v[0, 1]*v[1, 0]/(v[0, 0]*v[1, 1]))
        j += 1
        direct = -1 if abs(d) <= 2e-12 else int(d > 0)
        action = direct
        used = n > 0 and within.all() and arms[0, 0] != arms[1, 0]
        if used:
            order = arms[:, 0].argsort()
            require(jobs[j]["i"] == i and jobs[j]["sha"] == r["sha"], "tagged")
            np.testing.assert_array_equal(jobs[j]["points"], arms[order, :2])
            v = prob[j]
            ratio = v[:, 8:10].sum(1)/v[:, 6:8].sum(1)
            d = np.log(ratio[0]/ratio[1])
            j += 1
            action = -1 if abs(d) <= 2e-12 else int(order[int(d > 0)])
        if g["wrist"] == "both" and used:
            pts = np.array(g["points"])
            cost = np.linalg.norm(pts[None, :, :]-arms[:, None, :2], axis=2)
            margin = np.trace(cost[:, ::-1])-np.trace(cost)
            same, unique = margin > 1e-12, abs(margin) > 1e-12
            matches = cost if same else cost[:, ::-1]
            close = unique and 2*max(matches.diagonal()) < np.linalg.norm(pts[0]-pts[1])
            require(a["check"] == dict(unique=unique, located=close, identity=same,
                    action=unique and action >= 0 and (action ^ int(not same)) == g["side"],
                    cancelled=unique and not same and action == g["side"]), "assignment")
        else:
            require(a["check"] is None, "unknown assignment")
        base = action if n == 2 else direct
        high = np.where(valid, arms[:, 2], -np.inf)
        preds = dict(D=direct, R=base, W=action, A=int(valid.argmax()) if n == 1 else base,
                     B=direct if high[0] == high[1] else int(high.argmax()))
        require(a["pred"] == preds and a["y"] == g["side"] and a["n"] == n and a["used"] == used,
                "reconstructed prediction")
        for k in hit:
            hit[k].append(int(preds[k] == g["side"]))
    require(j == len(jobs) == len(z), "unused requests")
    hit = {k: np.array(vals) for k, vals in hit.items()}
    names = np.array([v["name"] for v in panel])
    for k, vals in hit.items():
        require(vals.sum() == expected["all"]["correct"][k], "overall")
        macro = np.mean([vals[names == s].mean() for s in sorted(set(names))])
        np.testing.assert_allclose(macro, expected["macro"][k], atol=1e-12, rtol=0)
    n = grouped(hit, dict(single=np.array(mask), all=np.ones(len(mask), bool)), expected["gaps"], names)
    return dict(answers=len(hit)*len(data), pairs=j, intervals=n, max_error=err)


def run(root, hake, q4, q8, out):
    score = root/"score"
    meta = load(score/"seal.json")
    verify(score, meta["files"])
    folders = dict(q4=q4, q8=q8)
    require(meta["captures"] == {k: digest(f/"seal.json") for k, f in folders.items()}, "model seals")
    panel, truth = [load(root/"panel"/(k+".json")) for k in ("rows", "truth")]
    labels(hake, panel, truth)
    exp, data = load(score/"results.json")["models"], load(score/"records.json")
    result = {k: check(f, root, panel, truth, data[k], exp[k]) for k, f in folders.items()}
    result["label_checks"] = len(panel)
    print(result)
    dump(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "hake", "q4", "q8", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
