"""Fit MQ158 on pinned, previously captured MirrorQA training responses.

python -B scripts/mq158_fit.py MQ16_FOLDER NEW_DIR
One CUDA card. Writes per-fold dual weights, out-of-fold margins and a seal.
No model loading, validation data, transformed targets or hyperparameter search.
"""
import argparse
from pathlib import Path
import sys
import time
import numpy as np

from mq8_data import digest, dump
from mq16_fit import verify, require, load, MODES
from mq158_kernel import fold

MODELS = {"q4": "Qwen3.5-4B", "q8": "Qwen3-VL-8B-Instruct"}
ORDER = ("native", "h", "r", "v")
FIT = "2a7579f94aa8b3217c05b4ee8518788b6a095f397e50237c3ed990e6d36a42e5"


def source(root):
    require(digest(root/"fit/seal.json") == FIT, "MQ16 version")
    pin = load(root/"fit/seal.json")
    require(digest(root/"plan/seal.json") == pin["inputs"], "training split")
    for model in MODELS.values():
        require(digest(root/model/"seal.json") == pin["sources"][model], "feature version")
    return verify(root)


def signature():
    me = Path(__file__).resolve()
    plan = me.parents[1]/"reports/mq158_frame/protocol.md"
    return {p.name: digest(p) for p in (plan, plan.with_name("projection.md"), me,
                                        me.with_name("mq158_kernel.py"))}


def run(root, out):
    import torch
    require(torch.cuda.device_count() == 1 and torch.cuda.is_available(), "one assigned GPU")
    torch.cuda.set_per_process_memory_fraction(.12, 0)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261230)
    t0 = time.monotonic()
    out.mkdir()
    before = signature()
    rows, idx, labels, folds, experiments, _ = source(root)
    require(set(experiments) == set(MODELS.values()), "model inventory")
    meta = dict(code=before, source=FIT, torch=str(torch.__version__), cuda=torch.version.cuda,
                hardware=torch.cuda.get_device_name(0), numpy=np.__version__,
                python=sys.version.split()[0], seed=20261230, precision="float64",
                labels="original training questions only", context=list(ORDER),
                files={}, inputs={}, n=len(labels), seconds={})
    for model, name in MODELS.items():
        t1 = time.monotonic()
        h, _, cfg, info, cost = experiments[name]
        meta["inputs"][model] = dict(revision=cfg["revision"], states=info["files"]["states.npy"],
                                     depth=cfg["depths"][1], slots=h.shape[-1],
                                     tokens={o: cost[o]["tokens"] for o in ORDER})
        views = torch.as_tensor(h[[MODES.index(k) for k in ORDER], :, 1], dtype=torch.float64, device="cuda")
        results = {}
        for held in range(4):
            train = folds != held
            mask = torch.as_tensor(train, device="cuda")
            target = torch.as_tensor(labels[train], device="cuda", dtype=views.dtype)
            state, pred = fold(views, mask, target)
            for k, v in pred.items():
                results.setdefault(k, np.full(len(labels), np.nan))[~train] = v.cpu().numpy()
            p = out/f"{model}.{held}.npz"
            np.savez(p, **{k: v.cpu().numpy() for k, v in state.items()})
            meta["files"][p.name] = digest(p)
            print(model, "held fold", held, "n", int((~train).sum()), "heads", len(pred), flush=True)
        require(all(np.isfinite(s).all() for s in results.values()), "missing scores")
        p = out/f"{model}.npz"
        np.savez(p, **results)
        meta["files"][p.name] = digest(p)
        meta["seconds"][model] = time.monotonic() - t1
        del views
    meta.update(elapsed=time.monotonic()-t0, peak_bytes=torch.cuda.max_memory_allocated())
    require(before == signature(), "source changed")
    dump(out/"seal.json", meta)
    print("sealed", digest(out/"seal.json"), meta["elapsed"], meta["peak_bytes"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.root, args.out)
