"""Generate then score MQ150 predictions on existing training archives.

python -B scripts/mq150_run.py predict RUNS NEW
python -B scripts/mq150_run.py score RUNS SEALED --pin SHA256 --output NEW_JSON
"""
import argparse
from pathlib import Path

import numpy as np

import mq150_data as data
import mq150_trust as trust
from mq8_data import digest, dump
from mq77_inputs import seal, MODELS
from mq77_policy import require
from mq101_audit import answers

SEED = 20261229
PANELS = ("mirror", "source", "transfer", "crossed")


def versions():
    paths = (Path(__file__), Path(data.__file__), Path(trust.__file__),
             Path(__file__).resolve().parents[1]/"reports/mq150_trust/protocol.md")
    return {p.name: digest(p) for p in paths}


def train_labels(root, z):
    y, photos = answers(data.run(root, "16_body"), z["ids"])
    require(len(y) == 609 and photos == set(z["sha"]), "training whitelist")
    return y


def predict(root, folder):
    version = versions()
    z = data.mirror(root)
    hico = data.hico(root)
    require(all(set(z["sha"]).isdisjoint(t["sha"]) for t in hico.values()), "image overlap")
    y = train_labels(root, z)
    pred, folds = trust.cross_fit(z, y)
    final = trust.fit(z, y)
    folder.mkdir()
    dump(folder/"heads.json", dict(folds=folds, final=final))
    for panel, rows in dict(mirror=z, **hico).items():
        response = pred if panel == "mirror" else trust.apply(rows, final)
        meta = {k: rows[k] for k in ("sha", "ids", "group", "clean", "part", "fold") if k in rows}
        np.savez(folder/(panel+".npz"), **response, **meta, active=rows["active"])
        print(panel, len(rows["group"]), int(rows["active"].sum()))
    require(version == versions(), "changed during fit")
    dump(folder/"seal.json", dict(version=version, files={p.name: digest(p) for p in folder.iterdir()}))
    print(digest(folder/"seal.json"))


def counts(delta):
    return dict(fix=(delta > 0).sum(0).tolist(), breakage=(delta < 0).sum(0).tolist())


def compare(hit, ref, groups):
    """Paired percentile intervals, retaining all rows of each resampled group."""
    inv = np.unique(groups, return_inverse=True)[1].reshape(-1)
    n = int(inv.max())+1
    mean = hit.mean(1)-ref.mean(1)
    miss = ref.any(1).astype(int)-hit.any(1).astype(int)
    mass = np.column_stack([np.bincount(inv, weights=v) for v in (mean, miss, np.ones(len(inv)))])
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(40):
        sums = mass[rng.integers(0, n, (250, n))].sum(1)
        samples.append(100*sums[:, :2]/sums[:, 2:])
    interval = np.percentile(np.vstack(samples), (2.5, 97.5), axis=0)
    stats = {}
    for j, (key, series) in enumerate((("mean_pp", mean), ("both_wrong_pp", miss))):
        stats[key] = np.round([100*series.mean(), *interval[:, j]], 4).tolist()
    return dict(**stats, **counts(hit.astype(int)-ref.astype(int)),
                rescue=int(sum(miss < 0)), lost=int(sum(miss > 0)))


def summarize(z, y, obj=None):
    ok = {k: z[k] == y[:, None] for k in ("D", "X", "K", "C", "A", "I", "B", "G")}
    n = len(y)
    require(n > 0 and np.isin(y, (-1, 1)).all(), "labels")
    summary = dict(n=n, groups=len(set(z["group"])), shared=int(z["active"].sum()),
                   conflict=(z["K"] != z["A"]).sum(0).tolist(), policies={})
    metrics = {"side": ok}
    if obj is not None:
        summary["box"] = int(sum(obj))
        metrics["joint"] = {k: v & obj[:, None] for k, v in ok.items()}
    for name, hits in metrics.items():
        rows = {}
        for k, v in hits.items():
            rows[k] = dict(correct=v.sum(0).tolist(), both_wrong=int(sum(~v.any(1))),
                           changes=(z[k] != z["A"]).sum(0).tolist(),
                           **counts(v.astype(int)-hits["A"].astype(int)))
        summary["policies"][name] = rows
        summary[name+"_delta"] = {k: compare(hits["G"], hits[k], z["group"]) for k in "AIB"}
    return summary


def check(panel):
    rows = panel["policies"]["side"]
    g = np.array(rows["G"]["correct"])
    tests = dict(each=bool((g >= rows["A"]["correct"]).all()))
    for ref in "AIB":
        tests["miss_"+ref] = rows["G"]["both_wrong"] < rows[ref]["both_wrong"]
        tests["sum_"+ref] = int(g.sum()) >= sum(rows[ref]["correct"])
    if "joint" in panel["policies"]:
        j = panel["policies"]["joint"]
        tests["joint"] = bool((np.array(j["G"]["correct"]) >= j["A"]["correct"]).all())
    return tests


def score(root, folder, stamp, output):
    from mq128_score import collect, outcome
    info = seal(folder, stamp)
    require(info["version"] == versions() and not output.exists(), "sealed code or destination")
    results = {}
    z = data.array(folder/"mirror.npz")
    y = train_labels(root, z)
    results["mirror"] = summarize(z, y)
    for part in sorted(set(z["part"])):
        take = z["part"] == part
        results[str(part)] = summarize(trust.subset(z, take), y[take])
    truth = collect(data.run(root, "128_hico"), data.HICO, data.run(root, "90_grounding"))
    for panel in PANELS[1:]:
        z = data.array(folder/(panel+".npz"))
        rows = truth[panel]
        data.same(z["sha"], [r["sha"] for r, *_ in rows])
        data.same(z["group"], [r["name"] for r, *_ in rows])
        data.same(z["A"], [[a[m]["P"] for m in MODELS] for _, a, _, _ in rows])
        y = np.array([t for _, _, _, t in rows])
        obj = np.array([outcome(r["boxes"]["P"], b, a[MODELS[0]]["P"], t)[0][0]
                        for r, a, b, t in rows], bool)
        results[panel] = summarize(z, y, obj)
        take = z["clean"]
        results[panel+"_clean"] = summarize(trust.subset(z, take), y[take], obj[take])
    tests = {name: check(results[name]) for name in ("mirror", "transfer")}
    advance = all(all(t.values()) for t in tests.values())
    dump(output, dict(results=results, criteria=tests, advance=advance, seed=SEED,
                      models=list(MODELS), predictions=stamp, version=info["version"]))
    print(tests, "advance", advance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("predict", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "predict":
        require(args.pin is None and args.output is None, "predict arguments")
        predict(args.root, args.folder)
    else:
        require(args.pin and args.output, "prediction pin and new output required")
        score(args.root, args.folder, args.pin, args.output)
