"""Single-GPU MQ152 pilot. No HICO labels or formal evaluation inputs.

python -B scripts/mq152_gpu.py INPUTS PIN NEW [--resume]
Use mq152_pilot.sh for the single-device guard. Archive scores before joining
references. A resume needs the same study, code, input, device type and seed.
"""
import argparse
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
import mq152_inputs as inputs
import mq152_net as net

SEEDS = (20261230, 20261231, 20270101)
ARCH = ("MLP", "Set")
STEPS = 64
PILOT = inputs.PLAN.with_name("pilot.md")


def record(pin):
    paths = [Path(mod.__file__) for mod in (inputs, net)]+[Path(__file__), inputs.PLAN, PILOT]
    return dict(inputs=pin, seeds=list(SEEDS), steps=STEPS, cpu=platform.python_version(),
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0), code={p.name: digest(p) for p in paths})


def save_checkpoint(path, state):
    # Unique files keep the previous valid checkpoint available during a write.
    pending = path.with_suffix(".tmp")
    with pending.open("xb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    pending.rename(path)
    dump(path.with_suffix(".json"), {"sha": digest(path)})


def run_head(z, train, task, arch, seed, folder, stamp):
    torch.manual_seed(seed)
    x = torch.as_tensor(z["x"][train], dtype=torch.float32, device="cuda")
    mask = torch.as_tensor(z["mask"][train], dtype=torch.bool, device="cuda")
    mean, std = net.standardize(x, mask)
    x = (x-mean)/std
    head = net.Head(x.shape[-1], task, arch).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.01, foreach=False)
    if task == "visor":
        indices = net.pairs(torch.as_tensor(z["y"][train], device="cuda"), mask)
    else:
        delta = torch.as_tensor(z["delta"][train], device="cuda", dtype=torch.float32)
        require(bool(delta.ne(0).any(0).all()), "missing choice supervision")
    start, history = 0, []
    folder.mkdir(exist_ok=True)
    markers = sorted(folder.glob("step-*.json"))
    if markers:
        file = markers[-1].with_suffix(".pt")
        require(digest(file) == load(markers[-1])["sha"], "checkpoint checksum")
        s = torch.load(file, map_location="cpu", weights_only=True)
        require(s["stamp"] == stamp and s["head"] == folder.name, "checkpoint identity")
        head.load_state_dict(s["params"])
        opt.load_state_dict(s["optimizer"])
        torch.set_rng_state(s["rng"])
        torch.cuda.set_rng_state(s["cuda"])
        start, history = s["step"], s["loss"]
    for step in range(start+1, STEPS+1):
        opt.zero_grad(set_to_none=True)
        pred = head(x, mask)
        loss = net.joint_loss(pred, indices) if task == "visor" else net.switch_loss(pred, delta)
        loss.backward()
        opt.step()
        if step == 1 or step % 16 == 0:
            history.append([step, float(loss.detach())])
            require(np.isfinite(history[-1][1]), "non-finite optimization")
        if step % 16 == 0:
            state = dict(stamp=stamp, head=folder.name, step=step, params=head.state_dict(),
                         optimizer=opt.state_dict(), loss=history, rng=torch.get_rng_state(),
                         cuda=torch.cuda.get_rng_state(), mean=mean, std=std)
            save_checkpoint(folder/f"step-{step:03d}-{time.time_ns()}.pt", state)
    return head.eval(), mean, std, history


@torch.no_grad()
def forward(model, x, mask, device):
    head, mean, std, _ = model
    a = torch.as_tensor(x, device=device, dtype=torch.float32)
    m = torch.as_tensor(mask, device=device, dtype=torch.bool)
    scores = head((a-mean)/std, m)
    keep = m if head.task == "visor" else torch.ones_like(scores, dtype=torch.bool)
    require(bool(torch.isfinite(scores[keep]).all()), "score")
    return scores.cpu().numpy()


def main(source, pin, out, resume):
    t = time.monotonic()
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one CUDA device required")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    info = record(pin)
    panels = inputs.checked(source, pin)
    out.mkdir(exist_ok=resume)
    if resume:
        require(load(out/"config.json") == info and not (out/"seal.json").exists(), "resume")
    else:
        dump(out/"config.json", info)
    stamp = digest(out/"config.json")
    print("Device", info["device"], info["torch"], info["cuda"], "config", stamp, flush=True)
    for arch in ARCH:
        for seed in SEEDS:
            name = arch+"_"+str(seed)
            final = out/name
            if (final/"seal.json").exists():
                require(seal(final, digest(final/"seal.json"))["model"] == stamp, "sealed seed")
                continue
            final.mkdir(exist_ok=resume)
            scores = {k: np.full(z["mask"].shape if k != "mirror" else (len(z["ids"]), 3),
                                 np.nan, dtype=np.float32) for k, z in panels.items()}
            stats = {}
            for task in ("visor", "mirror"):
                z = panels[task]
                require(len(np.unique(z["fold"])) == 4, "folds")
                for f in sorted(set(z["fold"])) + (["all"] if task == "visor" else []):
                    train = np.ones(len(z["ids"]), bool) if f == "all" else z["fold"] != f
                    key = name+"_"+task+"_"+str(f)
                    model = run_head(z, train, task, arch, seed, out/key, stamp)
                    stats[key] = dict(n=int(train.sum()), loss=model[-1],
                                      params=sum(p.numel() for p in model[0].parameters()))
                    if f == "all":
                        for p in inputs.PANELS[1:]:
                            scores[p][:] = forward(model, panels[p]["x"], panels[p]["mask"], "cuda")
                    else:
                        scores[task][~train] = forward(model, z["x"][~train], z["mask"][~train], "cuda")
                    print(key, stats[key]["n"], "steps", STEPS, "seconds", round(time.monotonic()-t, 2),
                          "peak_MiB", round(torch.cuda.max_memory_allocated()/2**20, 1), flush=True)
            require(all(not np.isnan(v).any() for v in scores.values()), "unpredicted rows")
            fname = "scores-"+str(time.time_ns())+".npz"
            np.savez(final/fname, **scores)
            dump(final/"seal.json", dict(model=stamp, heads=stats, files={fname: digest(final/fname)}))
    require(info == record(pin), "code changed")
    files = {str(p.relative_to(out)): digest(p) for p in out.glob("*/seal.json")}
    require(len(files) == 6, "six seed records")
    dump(out/"seal.json", dict(model=stamp, files=dict(files, **{"config.json": stamp}),
                               seconds=round(time.monotonic()-t, 3),
                               peak_bytes=torch.cuda.max_memory_allocated()))
    print("Prediction seal", digest(out/"seal.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("pin")
    p.add_argument("out", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    main(args.source, args.pin, args.out, args.resume)
