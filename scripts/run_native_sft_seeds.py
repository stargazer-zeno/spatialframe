"""Repeat the original-image SFT from its pinned base model for three registered seeds.

Run with controller RUN or worker RUN SEED [--smoke] from this checkout. The
controller serializes fresh training processes and audits their saved weights.
Only the frozen training release is opened. Output includes protocols, optimizer
step logs, LoRA adapters, memory/timing receipts and a final immutable hash list.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

import mirrorframe
from mirrorframe.io import sha256
import train_native_sft_v1 as frozen


SEEDS = (20261125, 20261126, 20261127)
RUNNER_SHA = "1dbb6505102405ac39e1bfb8a4aa831780f891f3f0312ce0d71ee26202f71b76"
BASE_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ROOT = Path(__file__).resolve().parents[1]
OLD_PROTOCOL = Path("/root/nas/spatialframe_tasks/visual-agent-rl-v1/artifacts/runs/native_sft_v1_20261120T145921Z_pengxingchen-91/train/protocol.json")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def binding():
    if Path.cwd() != ROOT or Path(mirrorframe.__file__).resolve().parent != ROOT / "src/mirrorframe":
        raise RuntimeError("Wrong checkout or Python import")
    hist = read(OLD_PROTOCOL)
    assert sha256(Path(frozen.__file__)) == hist["runner_sha256"] == RUNNER_SHA
    assert hist["dataset"] == frozen.HASHES and hist["seed"] == frozen.SEED == 20260920
    assert all(sha256(frozen.DATA / k) == v for k, v in frozen.HASHES.items())
    receipt = frozen.MODEL / ".spatialframe-download.json"
    base = read(receipt)
    assert base["status"] == "complete" and base["resolved_revision"] == BASE_REV
    assert all((frozen.MODEL / f["name"]).stat().st_size == f["bytes"] for f in base["files"])
    assert sha256(frozen.MODEL / "config.json") == hist["model_config_sha256"]
    return dict(seeds=SEEDS, model=hist["model"], revision=BASE_REV,
                base_receipt=sha256(receipt), base_files=base["files"], dataset=hist["dataset"],
                frozen_runner=RUNNER_SHA, historical_protocol=str(OLD_PROTOCOL),
                historical_protocol_sha256=sha256(OLD_PROTOCOL), wrapper_sha256=sha256(Path(__file__)),
                source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                environment=sys.executable, checkout=str(ROOT), training_only=True)


def unused_gpu():
    free, _ = frozen.free_gpus()
    active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                     "--format=csv,noheader"], text=True).splitlines()
    return any(uid not in active for _, uid in free)


def worker(out, seed, smoke):
    binding()
    deadline = time.monotonic() + 60
    while not unused_gpu():
        left = deadline - time.monotonic()
        if left <= 0:
            raise RuntimeError("No idle GPU within 60 seconds")
        time.sleep(min(10, left))
    start = time.monotonic()
    frozen.SEED = seed
    out.mkdir(parents=True, exist_ok=False)
    frozen.train(out, smoke)
    import torch
    save(out / "resource.json", dict(host=socket.gethostname(), process=os.getpid(),
         gpu=os.environ["CUDA_VISIBLE_DEVICES"], worker_wall_seconds=time.monotonic()-start,
         torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
         torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(), finished=utc()))


def audit(out, seed, smoke):
    import torch
    from safetensors.torch import load_file

    p, res, cost = [read(out / f) for f in ("protocol.json", "result.json", "resource.json")]
    steps = [json.loads(l) for l in (out / "steps.jsonl").read_text().splitlines()]
    n = 8 if smoke else 2247
    total = math.ceil(n / 8)
    assert p["seed"] == seed and p["smoke"] == res["smoke"] == smoke
    assert p["gpu"] == cost["gpu"] and cost["torch_peak_allocated_bytes"] > 0
    orig = read(OLD_PROTOCOL)
    for k in ("dataset","model","model_config_sha256","runner_sha256","epochs","accumulation","learning_rate","warmup","max_pixels","rank","alpha","weight_decay","dropout"):
        assert orig[k] == p[k], k
    ids = [json.loads(l)["id"] for l in (frozen.DATA/"train_inputs.jsonl").read_text().splitlines()]
    random.Random(seed).shuffle(ids)
    assert hashlib.sha256("\n".join(ids[:n]).encode()).hexdigest() == p["order_sha256"]
    assert len(steps) == p["steps"] == res["steps"] == total and p["samples"] == res["samples"] == n
    for i, s in enumerate(steps, 1):
        assert s["step"] == i and s["samples"] == min(8*i,n)
        assert s["lr"] == 1e-4 * min(i/8,(total-i+1)/max(1,total-8))
        assert all(math.isfinite(s[k]) for k in ("parameter_delta","loss","grad_norm","seconds"))
    assert steps[0]["parameter_delta"] > 0 and steps[-1]["parameter_delta"] > 0
    file = out / "adapter/adapter_model.safetensors"
    assert sha256(file) == res["weights_sha256"]
    weights = load_file(str(file), device="cpu")
    names = sorted(k for k in weights if ".lora_B." in k)
    assert len(names) * 2 == len(weights) and names
    for k in names:
        a = k.replace(".lora_B.", ".lora_A.")
        assert "language_model" in k and weights[k].shape[1] == weights[a].shape[0] == 8
        assert torch.isfinite(weights[a]).all() and torch.isfinite(weights[k]).all()
    assert any(torch.count_nonzero(weights[k]).item() for k in names)
    config = read(out/"adapter/adapter_config.json")
    assert config["r"] == 8 and config["lora_alpha"] == 16
    return dict(seed=seed, smoke=smoke, samples=n, steps=total,
                nonzero_probe=steps[-1]["parameter_delta"], named_lora_pairs=len(names),
                adapter=str(file.resolve()), sha256=res["weights_sha256"], order=p["order_sha256"],
                protocol_sha256=sha256(out/"protocol.json"), steps_sha256=sha256(out/"steps.jsonl"), **cost)


def controller(run):
    run.mkdir(parents=True, exist_ok=True)
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        b = binding()
        bound = run / "binding.json"
        if bound.exists():
            existing = read(bound)
            assert all(existing[k] == v for k,v in json.loads(json.dumps(b)).items() if k != "source"), "Changed run binding"
        else:
            save(bound,b)
        receipts = {}
        key = "prepare"
        try:
            for seed,smoke in [(SEEDS[0], True)]+[(s,False) for s in SEEDS]:
                key = "smoke" if smoke else str(seed)
                out = run / key
                if not (out/"resource.json").is_file():
                    if out.exists():
                        raise RuntimeError(f"Preserve partial {out}; use a fresh run for replacement")
                    log = run/(key+".log")
                    with log.open("xb") as stream:
                        command = [sys.executable, str(Path(__file__).resolve()), "worker", str(out), str(seed)]
                        if smoke:
                            command.append("--smoke")
                        p = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
                        save(run/"status.json",dict(status="running",stage=key,pid=p.pid,
                             controller=os.getpid(),host=socket.gethostname(),utc=utc()))
                        if p.wait():
                            raise RuntimeError(f"Worker {key} failed; see {log}")
                from torch import set_num_threads
                set_num_threads(2)
                receipts[key] = audit(out, seed, smoke)
                save(run/(key+"_audit.json"), receipts[key])
            formal=[receipts[str(s)] for s in SEEDS]
            assert len({a["sha256"] for a in formal})==len({a["order"] for a in formal})==3
            save(run/"freeze.json",dict(seeds=SEEDS,binding=sha256(bound),adapters=formal,utc=utc()))
            save(run/"status.json",dict(status="complete",stage="three_upstream_adapters",utc=utc()))
        except Exception as e:
            save(run/"status.json",dict(status="stopped",stage=key,error=repr(e),utc=utc()))
            raise


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmds=parser.add_subparsers(dest="stage",required=True)
    cmds.add_parser("controller").add_argument("path",type=Path)
    work=cmds.add_parser("worker")
    work.add_argument("path",type=Path)
    work.add_argument("seed",type=int,choices=SEEDS)
    work.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if args.stage=="controller":
        controller(args.path.resolve())
    else:
        worker(args.path.resolve(),args.seed,args.smoke)
