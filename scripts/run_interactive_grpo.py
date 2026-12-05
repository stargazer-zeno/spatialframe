"""Sequence smoke, three matched GRPO/CE pairs and evaluation on one idle GPU.

Usage: python scripts/run_interactive_grpo.py RUN. Each subprocess rechecks device
ownership. The persisted stage log and atomic batch checkpoints survive SSH disconnects.
"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def call(run, name, script, *args):
    with (run/(name+".log")).open("a", buffering=1) as log:
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),name,flush=True)
        subprocess.run([sys.executable,"-u","scripts/"+script,str(run),*map(str,args)],stdout=log,stderr=subprocess.STDOUT,check=True)


def main(run):
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seed=20261205
        for stage in ("refs","grpo","ce"):
            call(run,"smoke_"+stage,"interactive_grpo_train.py",stage,seed,"--smoke")
        call(run,"smoke_validation","interactive_grpo_audit.py","smoke")
        call(run,"full_refs","interactive_grpo_train.py","refs",seed)
        for seed in (20261205,20261206,20261207):
            for arm in ("grpo","ce"):
                call(run,f"{seed}_{arm}","interactive_grpo_train.py",arm,seed)
        call(run,"training_audit","interactive_grpo_audit.py","full")
        call(run,"evaluation","interactive_grpo_eval.py")
        print("Complete",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
