"""MQ159 nested training pilot. No backbone inference.

python -B scripts/mq159_fit.py TRAIN16 FULL_INPUTS COLOR_INPUTS FIT158 PIN158 OUT
Pass a new output directory. One GPU visible, or pass --cpu with GPUs hidden. Writes private fold records.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, MODES
from mq158_kernel import fold
from mq158_fit import MODELS, ORDER
from mq159_data import inputs, signature, HEADS, COLOR, PINS
from mq159_gate import masks, review, features, actions, POLICIES


def train_inner(views, folds, masked, held):
    import torch
    require(np.all(masked[folds == held] == 0), "unmasked")
    inner_scores = np.full((len(folds), len(HEADS)), np.nan)
    results = {}
    for inner in range(4):
        if inner == held:
            continue
        ids, train = masks(folds, held, inner)
        sub = views[:, torch.as_tensor(ids, device=views.device)]
        fit_mask = torch.as_tensor(train, device=views.device)
        target = torch.as_tensor(masked[ids[train]], device=views.device, dtype=views.dtype)
        w, pred = fold(sub, fit_mask, target)
        val = ids[~train]
        require(len(val) == 268 and train.sum() == 536 and np.isnan(inner_scores[val]).all(),
                "split coverage")
        inner_scores[val] = np.column_stack([pred[k].cpu().numpy() for k in HEADS])
        results[f"coef{inner}"] = np.stack([w[k].cpu().numpy() for k in HEADS])
    require(np.isfinite(inner_scores[folds != held]).all() and np.isnan(inner_scores[folds == held]).all(),
            "outer contamination")
    results["inner"] = inner_scores[folds != held]
    return inner_scores, results


def run(root, full, colors, prior, pin, out, cpu=False):
    import torch
    device = "cpu" if cpu else "cuda"
    if cpu:
        require(torch.cuda.device_count() == 0 and torch.get_num_threads() == 1, "single CPU only")
    else:
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one visible GPU required")
        torch.cuda.set_per_process_memory_fraction(.12, 0)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261230)
    start = time.monotonic()
    out.mkdir()
    sig = signature()
    y, folds, archives, cohort, pairs, outer, model_info = inputs(root, full, colors, prior, pin)
    ids = cohort["ids"][cohort["active"]]
    meta = dict(code=sig, models=model_info, prior=pin, colors=COLOR, full=PINS, seed=20261230,
                dtype="float64", penalty=1, outer=4, inner=3, heads=list(HEADS),
                policies=list(POLICIES), torch=str(torch.__version__), numpy=np.__version__,
                python=sys.version.split()[0], device=device,
                gpu=None if cpu else torch.cuda.get_device_name(0),
                cuda=torch.version.cuda, files={}, timings={})
    for m, name in MODELS.items():
        h = archives[name][0]
        views = torch.as_tensor(h[[MODES.index(k) for k in ORDER], :, 1],
                                dtype=torch.float64, device=device)
        for held in range(4):
            now = time.monotonic()
            masked = np.where(folds == held, 0, y)
            inner, banks = train_inner(views, folds, masked, held)
            test = folds[ids] == held
            learn = ids[~test]
            test_scores = outer[m][test]
            estimates, record = review(pairs[m][~test], inner[learn], masked[learn],
                                       pairs[m][test], test_scores)
            _, eligible, _ = features(pairs[m][test], test_scores)
            path = out/f"{m}.{held}.npz"
            np.savez(path, **banks, estimates=estimates, action=actions(eligible, estimates))
            audit = path.with_suffix(".json")
            dump(audit, record)
            for item in (path, audit):
                meta["files"][item.name] = digest(item)
            elapsed = time.monotonic()-now
            meta["timings"][path.stem] = elapsed
            print(m, "outer", held, "inner conflicts", record["n"], "outer eligible",
                  int(eligible.sum()), "seconds", round(elapsed, 3), flush=True)
            if m == "q4" and held == 0:
                require(time.monotonic()-start + 7*elapsed < 540, "projected budget")
        del views
    require(signature() == sig, "fitting code changed")
    meta.update(elapsed=time.monotonic()-start, peak_bytes=None if cpu else torch.cuda.max_memory_allocated())
    dump(out/"seal.json", meta)
    print("sealed", digest(out/"seal.json"), meta["elapsed"], meta["peak_bytes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "full", "colors", "prior", "pin", "out"):
        parser.add_argument(arg, type=str if arg == "pin" else Path)
    parser.add_argument("--cpu", action="store_true")
    run(**vars(parser.parse_args()))
