"""Replay final MQ152 checkpoints on CPU and compare sealed GPU decisions.

python -B scripts/mq152_replay.py INPUTS PIN GPU HASH
Verifies all checkpoint checksums, fold statistics, finite scores and decisions.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from mq8_data import digest
from mq77_inputs import load, seal
from mq77_policy import require
import mq152_inputs as inputs
import mq152_net as net
from mq152_gpu import forward, ARCH, SEEDS, STEPS


def checkpoint(path, stamp, history):
    paths = sorted(path.glob("step-*.json"))
    steps = set()
    for marker in paths:
        require(digest(marker.with_suffix(".pt")) == load(marker)["sha"], "checkpoint hash")
        steps.add(int(marker.name.split("-")[1]))
    require(steps == set(range(16, STEPS+1, 16)), "checkpoint coverage")
    obj = torch.load(paths[-1].with_suffix(".pt"), map_location="cpu", weights_only=True)
    require(obj["head"] == path.name and obj["stamp"] == stamp and obj["step"] == STEPS
            and obj["loss"] == history, "checkpoint identity")
    return obj, len(paths)


def replay(inp, pin, gpu, gpu_sha):
    torch.set_num_threads(1)
    panels = inputs.checked(inp, pin)
    meta = seal(gpu, gpu_sha)
    stamp = meta["model"]
    require(load(gpu/"config.json", stamp)["inputs"] == pin, "config")
    max_diff, checks, heads, decisions, changed = 0., 0, 0, 0, 0
    for arch in ARCH:
        for seed in SEEDS:
            name = arch+"_"+str(seed)
            d = seal(gpu/name, meta["files"][name+"/seal.json"])
            prior = inputs.array(gpu/name/next(iter(d["files"])))
            for key, v in d["heads"].items():
                obj, n = checkpoint(gpu/key, stamp, v["loss"])
                checks += n
                heads += 1
                task, f = key.split("_")[-2:]
                z = panels[task]
                use = np.ones(len(z["ids"]), bool) if f == "all" else z["fold"] != int(f)
                require(int(use.sum()) == v["n"], "training fold")
                m, s = net.standardize(torch.Tensor(z["x"][use]), torch.from_numpy(z["mask"][use]))
                torch.testing.assert_close(m, obj["mean"])
                torch.testing.assert_close(s, obj["std"])
                model = net.Head(z["x"].shape[-1], task, arch)
                model.load_state_dict(obj["params"])
                state = (model.eval(), obj["mean"], obj["std"], None)
                for p in inputs.PANELS[1:] if f == "all" else [task]:
                    raw = panels[p]
                    ix = slice(None) if f == "all" else ~use
                    scores = forward(state, raw["x"][ix], raw["mask"][ix], "cpu")
                    old = prior[p][ix]
                    np.testing.assert_allclose(scores, old, rtol=1e-5, atol=1e-5)
                    valid = np.isfinite(scores)
                    max_diff = max(max_diff, float(abs(scores[valid]-old[valid]).max()))
                    diff = (scores > 0) != (old > 0) if p == "mirror" else scores.argmax(1) != old.argmax(1)
                    changed += int(diff.sum())
                    decisions += diff.size
    print("Checked", checks, "checkpoints", heads, "heads", decisions, "decisions",
          "max absolute difference", max_diff, "changed decisions", changed)
    require(heads == 54 and decisions == 6*(665+65+109+48+223*3) and not changed, "decision replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inp", type=Path)
    parser.add_argument("pin")
    parser.add_argument("gpu", type=Path)
    parser.add_argument("gpu_sha")
    replay(**vars(parser.parse_args()))
