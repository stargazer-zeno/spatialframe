"""Run an MQ151 CPU study from verified training caches in three steps.

python -B scripts/mq151_run.py prepare RUNS INPUTS
python -B scripts/mq151_run.py predict RUNS INPUTS FIT --pin INPUTS_SHA
python -B scripts/mq151_run.py score RUNS FIT REPORT_JSON --pin FIT_SHA
See reports/mq151_binding/README.md for archives and costs.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import seal, load, MODELS
from mq77_policy import require
import mq151_data as data
import mq151_rank as rank
import mq151_stats as stats


def version():
    paths = [Path(m.__file__) for m in (data, rank, stats)]
    paths.extend([Path(__file__), Path(__file__).resolve().parents[1]/"reports/mq151_binding/protocol.md"])
    return {p.name: digest(p) for p in paths}


def close(folder, code, inputs=None):
    require(version() == code, "version changed")
    files = {p.name: digest(p) for p in folder.iterdir()}
    dump(folder/"seal.json", dict(files=files, code=code, inputs=inputs))
    print(digest(folder/"seal.json"))


def prepare(root, out):
    code = version()
    data.prepare(root, out)
    close(out, code)


def predict(root, inp, stamp, out):
    meta = seal(inp, stamp)
    require(meta["code"] == version(), "version")
    rows = load(inp/"inputs.json")
    vis = rows.pop("visor")
    refs, _ = data.visor_truth(root, vis)
    answers, heads = rank.train(vis, refs, rows)
    z = data.array(inp/"mirror.npz")
    y, fold = data.mirror_truth(root, z)
    pred, coefs = rank.mirror(z, load(inp/"routes.json"), y, fold)
    out.mkdir()
    dump(out/"heads.json", dict(visor=heads, mirror=coefs))
    dump(out/"answers.json", answers)
    np.savez(out/"switch.npz", **pred)
    print(heads["final"]["counts"])
    close(out, meta["code"], stamp)


def score(root, folder, pin, out):
    meta = seal(folder, pin)
    inputs = folder.parent/"inputs"
    require(meta["code"] == version() == seal(inputs, meta["inputs"])["code"] and not out.exists(),
            "version or output")
    rows, predictions = load(inputs/"inputs.json"), load(folder/"answers.json")
    vis = rows.pop("visor")
    refs, pairs = data.visor_truth(root, vis)
    result = dict(protocol=meta["code"], predictions=pin, inputs=meta["inputs"], seed=stats.SEED,
                  fit={k: v["counts"] for k, v in load(folder/"heads.json")["visor"].items()})
    result["visor"] = stats.panel(vis, refs, predictions["visor"], pairs=pairs)
    result["visor"]["audit"] = stats.describe(vis, refs)
    result["visor"]["fees"] = sum(x["fee"] for x in vis)
    v = result["visor"]
    require(v["n"] == 794 and v["arms"]["A"]["hits"][1:] == [383, 261]
            and v["arms"]["W"]["hits"][2] == 263 and v["paired"]["hits"]["A"] == 57,
            "VISOR historical score")
    truth = data.hico_truth(root, rows)
    for k, panel in rows.items():
        t = truth[k]
        result[k] = dict(audit=stats.describe(panel, t))
        for i, m in enumerate(MODELS):
            for clean in (False, True):
                result[k][m+("_clean" if clean else "")] = stats.panel(
                    panel, t, predictions[k], model=i, clean=clean)
    z = data.array(inputs/"mirror.npz")
    y, _ = data.mirror_truth(root, z)
    result["mirror"] = stats.mirror(z, load(inputs/"routes.json"), y, data.array(folder/"switch.npz"))
    require(result["mirror"]["correct"] == [483, 488, 476], "MirrorQA history")
    print("VISOR", {k: (v["hits"][2], v["gain"], v["harm"]) for k, v in v["arms"].items()})
    for m in MODELS:
        print("HICO transfer", m, {k: r["hits"][2] for k, r in result["transfer"][m]["arms"].items()})
    print("MirrorQA", result["mirror"]["learned"]["correct"])
    dump(out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["prepare", "predict", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", nargs="?", type=Path)
    p.add_argument("--pin")
    a = p.parse_args()
    if a.step == "prepare":
        require(a.source.name == "inputs" and not a.out and not a.pin, "use a fresh inputs directory")
        prepare(a.root, a.source)
    else:
        require(a.pin and a.out, "pin and new output")
        if a.step == "predict":
            require(a.out.parent == a.source.parent, "keep inputs and fit together")
            predict(a.root, a.source, a.pin, a.out)
        else:
            score(a.root, a.source, a.pin, a.out)
