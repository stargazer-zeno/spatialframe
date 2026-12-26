"""Post-hoc one-answer rescoring under the MQ26 supplemental protocol.

Usage: python -B scripts/mq26_single.py MQ16 MQ25 FIT NEW.json.
No changes to probes, first-pass scoring, teacher signals or calibration.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import checked, dump, digest, DATA, read
from mq16_fit import require, load
from mq16_score import Cluster, DRAWS
from mq23_transfer import verify
from mq25_data import locked, MODELS, MQ16, SEED
from mq25_score import sign
from mq26_fit import REPORT, MQ25
from mq26_score import sealed


def answers(margins, tags):
    """Select an output without holding the answer key. Low confidence is offline."""
    a, h = tags.T
    use, rare = h != 0, h > 0
    require(np.array_equal(use, a != 0) and np.isin(tags, (-1, 0, 1)).all()
            and margins.shape == (len(use), 2) and np.isfinite(margins).all(), "single inputs")
    mean = margins.mean(1)
    base = sign(mean)
    loc = np.flatnonzero(use)
    select = loc[np.argsort(abs(mean[use]), kind="stable")[:int(rare.sum())]]
    low = np.zeros(len(h), dtype=bool)
    low[select] = True
    return dict(A=base, B=np.where(use, a*h, base), R=np.where(rare, a*h, base),
                F=np.where(use, -a, base), low=np.where(low, a*h, base))


def summarize(pred, tags, y, q):
    ok = {k: v == y for k, v in pred.items()}
    use = tags[:, 1] != 0
    num = int((tags[:, 1] > 0).sum())
    result = {}
    rng = np.random.default_rng(SEED)
    diff = ok["B"][use].astype(int)-ok["A"][use]
    draws = np.array([rng.choice(diff, num, replace=False).sum() for _ in range(DRAWS)])
    observed = int(ok["R"].sum()-ok["A"].sum())
    result["random"] = dict(switched=num, n=DRAWS, observed=observed, mean=float(draws.mean()),
                            ge=int((draws >= observed).sum()), p95=float(np.percentile(draws, 95)))
    for key, mask in (("all", np.ones(len(y), bool)), ("covered", use)):
        b = Cluster(q[mask])
        contrasts = {k+"_A": b.diff(v[mask], ok["A"][mask]) for k, v in ok.items() if k != "A"}
        contrasts["R_B"] = b.diff(ok["R"][mask], ok["B"][mask])
        result[key] = dict(n=int(mask.sum()), prompts=len(set(q[mask])),
                           hits={k: int(v[mask].sum()) for k, v in ok.items()},
                           ties={k: int((v[mask] == 0).sum()) for k, v in pred.items()},
                           contrasts=contrasts)
    return result


def run(source, previous, fit, out):
    _, data = sealed(fit)
    verify(source, MQ16)
    verify(previous, MQ25)
    verify(previous/"fit", load(previous/"fit/seal.json")["files"])
    tags = locked(previous/"aux")
    plan = source/"plan"
    rows, idx = [checked(plan, n+".jsonl", "seal.json") for n in ("public", "index")]
    hand = np.flatnonzero([r["part"] == "hand" for r in idx])
    q = np.array([rows[i]["question"] for i in hand])
    predictions = {}
    for k in MODELS:
        with np.load(previous/"fit"/k/"pred.npz", allow_pickle=False) as f:
            require(np.array_equal(f["index"], hand) and
                    np.array_equal(np.flatnonzero(tags[k][:, 1]), data["index"]), "cohort")
            predictions[k] = answers(f["direct"], tags[k][hand])
    require(load(plan/"seal.json")["manifest"] == digest(DATA/"manifest.json"), "manifest")
    verify(DATA, {"train_gold.jsonl": load(DATA/"manifest.json")["outputs"]["train_gold.jsonl"]})
    gold = {r["id"]: r["answer"] for r in read(DATA/"train_gold.jsonl")}
    y = np.array([{"A": -1, "B": 1}[gold[idx[i]["id"]]] for i in hand])
    results = {k: summarize(predictions[k], tags[k][hand], y, q) for k in MODELS}
    dump(out, dict(models=results, post_hoc=True, seed=SEED, draws=DRAWS,
                   protocol=digest(REPORT/"single.md"), code=digest(Path(__file__))))
    for key, v in results.items():
        print(key, v["all"]["hits"], v["covered"]["hits"], v["random"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "fit", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
