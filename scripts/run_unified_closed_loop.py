"""Coordinate sequential paired training, gated replications and sealed official evaluation.

Usage: run_unified_closed_loop.py RUN [--after-trainer-pid PID] inside server tmux.
Without a predecessor this command prepares and trains the initial pair as well.
The optional pidfd attaches only to the named run's initial training controller.
Stages keep source-bound receipts and independent reloads on the shared NAS.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import select
import subprocess
import sys

from unified_closed_loop_eval import FIRST_SEED,check_freeze,dev_decision,models,read,sha256
from unified_closed_loop_train import atom

TRAIN="scripts/unified_closed_loop_train.py"
EVAL="scripts/unified_closed_loop_eval.py"
REPORT="scripts/report_unified_closed_loop.py"


def now():
    return datetime.now(timezone.utc).isoformat()


def wait_previous(pid,run):
    # A kernel pidfd cannot follow a later process that reuses the numeric PID.
    if hasattr(os,"pidfd_open"):
        fd=os.pidfd_open(pid)
    else:
        import ctypes
        libc=ctypes.CDLL(None,use_errno=True)
        fd=libc.pidfd_open(pid,0)
        if fd<0:
            err=ctypes.get_errno()
            raise OSError(err,os.strerror(err))
    try:
        args=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if not any(s.endswith(b"/spatial-loop-train-first.sh") for s in args) or not any(Path(os.fsdecode(s)).name==run.name for s in args if s):
            raise RuntimeError("Training controller identity mismatch")
        poll=select.poll()
        poll.register(fd,select.POLLIN)
        poll.poll()
    finally:os.close(fd)


def initial_stages(run):
    if not (run/"protocol.json").exists():
        if run.exists():
            raise RuntimeError("Incomplete preparation: preserve this directory and start a fresh run")
        subprocess.run([sys.executable,TRAIN,str(run),"prepare"],check=True)
    for stage,smoke in [("balanced",True),("balanced",False),("references",False),
                        ("rl",True),("ce",True),("rl",False),("ce",False)]:
        name=stage if stage=="balanced" else f"{stage}_{FIRST_SEED}"
        directory=run/(("smoke_" if smoke else "")+name)
        if stage=="references":
            if (run/"references.json").exists():
                ref=read(run/"references.json")
                assert ref["parent"]==read(run/"balanced/result.json")["sha"] and ref["protocol"]==sha256(run/"protocol.json")
                continue
        elif (directory/"result.json").exists():
            info=read(directory/"result.json")
            assert info["protocol"]==sha256(run/"protocol.json") and info["sha"]==sha256(directory/"adapter/adapter_model.safetensors")
            continue
        elif (directory/"steps").exists():
            import torch
            ck=directory/"resume.pt"
            last=torch.load(ck,map_location="cpu",weights_only=False)["step"] if ck.exists() else 0
            for p in sorted((directory/"steps").glob("*.json")):
                if int(p.stem)>last:
                    archived=directory/("uncheckpointed_"+now().replace(":","-"))
                    archived.mkdir(exist_ok=True)
                    p.rename(archived/p.name)
        cmd=[sys.executable,TRAIN,str(run),stage]
        if smoke:cmd.append("--smoke")
        subprocess.run(cmd,check=True)


def sequence(run):
    def step(key,script,*args):
        receipt=run/"controller"/(key+".json")
        cmd=[sys.executable,script,str(run),*map(str,args)]
        bound=dict(command=cmd,code=sha256(script),train_protocol=sha256(run/"protocol.json"))
        if receipt.exists():
            assert read(receipt)["bound"]==bound
            return
        atom(run/"controller/status.json",dict(stage=key,started=now(),status="running"))
        since=now()
        print(since,key,flush=True)
        subprocess.run(cmd,check=True)
        atom(receipt,dict(bound=bound,started=since,completed=now()))
    def evaluate(n,split,phase):
        step(f"{split}_{n}_{phase}",EVAL,phase,"--name",n,"--split",split)
    for n in ("balanced",f"rl_{FIRST_SEED}",f"ce_{FIRST_SEED}"):
        if not (run/n/"result.json").exists():
            raise RuntimeError("Initial training incomplete: "+n)
        for phase in ("route","finish","grade"):
            evaluate(n,"val",phase)
    step("decision",EVAL,"decision")
    seeds=dev_decision(run)
    for seed in seeds[1:]:
        for arm in ("rl","ce"):
            n=f"{arm}_{seed}"
            step("train_"+n,TRAIN,arm,"--seed",seed)
            for phase in ("route","finish","grade"):
                evaluate(n,"val",phase)
    step("freeze",EVAL,"freeze")
    check_freeze(run)
    for n in models(seeds):evaluate(n,"test","route")
    for phase in ("packet","candidates","api"):step("test_tools_"+phase,EVAL,phase)
    for n in models(seeds):
        for phase in ("finish","grade"):evaluate(n,"test",phase)
    step("report",REPORT,run/"delivery")
    with (run/"final_unittest.log").open("w") as f:
        subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],stdout=f,stderr=subprocess.STDOUT,check=True)
    atom(run/"controller/status.json",dict(status="complete",completed=now(),report=sha256(run/"delivery/files.json"),tests=sha256(run/"final_unittest.log")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--after-trainer-pid",type=int)
    args=p.parse_args();run=args.run.resolve()
    os.environ.setdefault("OMP_NUM_THREADS","4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
    try:
        if args.after_trainer_pid:
            atom(run/"controller/status.json",dict(status="attached_to_training",pid=args.after_trainer_pid,started=now()))
            wait_previous(args.after_trainer_pid,run)
        else:
            initial_stages(run)
        sequence(run)
    except Exception as e:
        state=read(run/"controller/status.json") if (run/"controller/status.json").exists() else {}
        atom(run/"controller/status.json",dict(status="failed",prior=state,error=str(e),time=now()))
        raise
