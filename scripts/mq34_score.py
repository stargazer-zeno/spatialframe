"""Freeze both models before opening training answers, then score MQ34.

python -B scripts/mq34_score.py hands MQ16 MQ8 MQ30_FIT NEW --previous MQ28
For lower, add --target FIRST SECOND CAPTURE Q4 Q8 instead of --previous.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import dump, digest
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import components, plan, labels, LOWER
from mq34_joint import replay_hands, MODELS, METHODS, FIT
from mq34_stats import score


def run(mode, base, archive, fit, out, previous=None, target=None):
    require(__debug__ and mode in ("hands", "lower"), "mode")
    public, idx, folds, parts = plan(base)
    out.mkdir()
    if mode == "hands":
        require(previous and not target, "need MQ28")
        predictions = {"hand": {k: replay_hands(archive, previous, fit, public, idx, folds, k)
                                 for k in MODELS}}
        inputs = dict(source="archived", verification="raw-and-frozen")
    else:
        from mq34_target import reconstruct
        require(not previous and target, "need capture plus both models")
        predictions, inputs = reconstruct(target, public, idx, folds, archive, fit)
    files = {}
    common = None
    for branch, both in predictions.items():
        require(set(both) == set(MODELS), "models incomplete")
        for k, pred in both.items():
            if common is None:
                common = pred["index"]
            require(np.array_equal(common, pred["index"])
                    and np.array_equal(pred["h"], both["q4"]["h"]), "misaligned")
            p = out/(branch+"_"+k+".npz")
            np.savez(p, **pred)
            files[p.name] = digest(p)
    if mode == "lower":
        require(np.array_equal(common, np.flatnonzero(np.isin(parts, LOWER))), "not full lower cohort")
    else:
        require(len(common) == len(set(common)) == 240 and (parts[common] == "hand").all(), "not hand")
    seal = out/"decisions.json"
    dump(seal, dict(fit=FIT, inputs=inputs, files=files, mode=mode,
                    protocol=digest(Path("reports/mq34_joint/protocol.md")),
                    code={p.name: digest(p) for p in Path(__file__).parent.glob("mq34*.py")
                          if mode != "hands" or p.stem in {"mq34_score", "mq34_stats", "mq34_joint", "mq34_views"}}))
    verify(out, load(seal)["files"])
    # Labels are not requested until both models and all conditions are sealed.
    answers = labels(idx, ("hand",) if mode == "hands" else LOWER)[common]
    groups = components(public, idx)[common]
    results = {}
    for branch in predictions:
        for part in (("hand",) if mode == "hands" else (*LOWER, "lower")):
            mask = np.ones(len(common), bool) if part == "lower" else parts[common] == part
            cells = {}
            for k in MODELS:
                with np.load(out/(branch+"_"+k+".npz"), allow_pickle=False) as data:
                    pred = {j: data[j][mask] for j in (*METHODS, "h")}
                cells[k] = score(pred, answers[mask], groups[mask])
            results[branch+"_"+part] = dict(scores=cells, robust=all(v["robust"] for v in cells.values()))
    dump(out/"summary.json", dict(mode=mode, results=results))
    dump(out/"seal.json", {"files": {f: digest(out/f) for f in ("summary.json", "decisions.json")}})
    for k, v in results.items():
        print(k, v["robust"], [r["methods"]["M"] for r in v["scores"].values()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("hands", "lower"))
    for k in ("base", "archive", "fit", "out"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--target", nargs=5, type=Path)
    run(**vars(cli.parse_args()))
