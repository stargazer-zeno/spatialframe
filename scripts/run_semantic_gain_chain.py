"""Run the semantic evidence study in its own checkout as upstream scoring finishes.

Use system Python on the scoring host, pass RUN, the absolute UPSTREAM run and its
controller PID. Training starts only after its source-group fitted policy exists.
Development follows successful upstream completion. Commands, failures, tests and
outputs persist under RUN. No GPU or API requests are made by this controller.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import select
import subprocess
import sys
from datetime import datetime, timezone


def status(path, stage, state):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(stage=stage,status=state,utc=datetime.now(timezone.utc).isoformat()),indent=2))
    os.replace(tmp,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("upstream",type=Path)
    parser.add_argument("upstream_pid",type=int)
    args=parser.parse_args()
    run,up=args.run.resolve(),args.upstream.resolve()
    run.mkdir(parents=True,exist_ok=True)
    py=os.environ.get("SPATIALFRAME_PYTHON","/opt/conda/envs/spatialframe/bin/python")
    env=dict(os.environ,PYTHONPATH=str(Path.cwd()/"src")+os.pathsep+str(Path.cwd()/"scripts"),
             OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
    stat=run/"controller.json"
    upstream_state=Path(str(up)+".status")
    stage="attach"
    def finished():
        fields=upstream_state.read_text().split()
        if fields[1]=="failed":
            raise RuntimeError("Upstream exited unsuccessfully at "+fields[-1])
        return fields[1]=="complete"
    with (run/"chain.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        handle=None
        try:
            if not finished():
                cmd=Path("/proc",str(args.upstream_pid),"cmdline").read_bytes().split(b"\x00")
                if not any(x.endswith(b"scripts/run_native_gain_gate.sh") for x in cmd) or not any(Path(os.fsdecode(x)).name==up.name for x in cmd if x):
                    raise RuntimeError("Upstream process identity mismatch")
                handle=os.pidfd_open(args.upstream_pid)
            def wait_for(ready):
                while not ready():
                    if finished() or handle is None:
                        if not ready():raise RuntimeError("Required upstream output missing")
                        break
                    poll=select.poll();poll.register(handle,select.POLLIN)
                    if poll.poll(30000) and not finished():
                        raise RuntimeError("Upstream exited before completing")
            for stage in ("smoke","train","dev","report","unittest"):
                status(stat,stage,"waiting_on_inputs")
                if stage=="train":
                    wait_for(lambda:(up/"gate/fit/policy.json").is_file())
                if stage=="dev":
                    wait_for(finished)
                status(stat,stage,"running")
                if stage=="unittest":
                    with (run/"final_unittest.log").open("w") as stream:
                        subprocess.run([py,"-m","unittest","discover","-s","tests","-v"],stdout=stream,stderr=subprocess.STDOUT,env=env,check=True)
                elif stage=="report":
                    subprocess.run([py,"scripts/report_semantic_gain.py",str(run)],env=env,check=True)
                else:
                    subprocess.run([py,"scripts/run_semantic_gain_study.py",str(run),str(up),stage],env=env,check=True)
            status(stat,stage,"complete")
        except Exception:
            status(stat,stage,"failed")
            raise
        finally:
            if handle is not None:os.close(handle)


if __name__=="__main__":
    main()
