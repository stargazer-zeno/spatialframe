"""Schedule one CPU-only joint study on completion of the isolated seed chain and public observations.

Use with OUT OLD_CHAIN_PID DEV_COLLECTION_PID. Validated Linux pidfds wake the event.
It never polls for or reserves a GPU. One retry is allowed for a transient OS failure.
Study and publication processes reuse only identically bound atomic outputs.
"""
import argparse
import errno
import fcntl
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import time

from handoff_native_chain_replication import identity, open_pid
from mirrorframe.pipeline_full import atom
from native_chain_scores import check, load, sha
import run_native_joint_evidence as run

EVENT_SECONDS=18*3600
RETRY_ERRNOS={errno.EIO,errno.EAGAIN,errno.ETIMEDOUT,errno.ESTALE,errno.EINTR,errno.ECONNRESET}


def ready(path,stage):
    file=path/"status.json"
    if not file.exists(): return False
    s=load(file)
    return (s.get("status"),s.get("stage"))==("complete",stage)


def check_owner(kind,owner,root):
    args=owner["args"]
    if kind=="old_chain":
        check(any(Path(a).name=="handoff_native_chain_replication.py" for a in args) and str(root) in args,
              "Foreign independent-chain process")
    else:
        cwd=Path("/proc",str(owner["pid"]),"cwd").resolve()
        legacy=run.BASE/"visual-agent-rl-v1"
        check(cwd==legacy and "scripts/animal_pose_development.py" in " ".join(args) and
              str(root.relative_to(legacy)) in " ".join(args) and "audit" in " ".join(args),
              "Foreign public-evidence collection process")


def dependencies(out,old_pid,dev_pid):
    upstream={"old_chain":(run.OLD,old_pid,"unittest"),"public_development":(run.DEV_PUBLIC,dev_pid,"audited")}
    poll=select.poll();handles={};owners={}
    try:
        for k,(path,pid,stage) in upstream.items():
            if ready(path,stage):
                owners[k]=dict(already_complete=True,path=str(path));continue
            try:
                first=identity(pid);check_owner(k,first,path)
                fd=open_pid(pid)
                try:
                    check(identity(pid)==first,"Original PID changed at event registration")
                except BaseException:
                    os.close(fd);raise
            except (ProcessLookupError,FileNotFoundError):
                if ready(path,stage):
                    owners[k]=dict(completed_during_registration=True,path=str(path));continue
                raise
            handles[fd]=k;poll.register(fd,select.POLLIN);owners[k]=first
        info=dict(event_pid=os.getpid(),host=socket.gethostname(),attached=run.now(),deadline_seconds=EVENT_SECONDS,owners=owners,
                  public_dev_run=str(run.DEV_PUBLIC),independent_chain=str(run.OLD),scope="CPU-only")
        atom(out/"event_attached.json",info)
        end=time.monotonic()+EVENT_SECONDS
        while handles:
            left=end-time.monotonic()
            check(left>0,"Upstream event deadline")
            for fd,_ in poll.poll(max(1,int(left*1000))):
                name=handles.pop(fd);poll.unregister(fd);os.close(fd)
                path,_,stage=upstream[name]
                check(ready(path,stage),"Upstream terminated before successful release: "+name)
        check(all(ready(path,stage) for path,_,stage in upstream.values()),"Upstream lost completion status")
    finally:
        for fd in handles:os.close(fd)


def launch(out,old_pid,dev_pid):
    check((out/"cpu_smoke/receipt.json").is_file(),"Real smoke must be complete")
    with (out/"scheduled.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        record=dict(start=run.now(),pid=os.getpid(),host=socket.gethostname(),attempts=0)
        try:
            dependencies(out,old_pid,dev_pid)
            run.frozen_upstream(run.OLD,run.DEV_PUBLIC)
            # Prevent third-party training packages from discovering or allocating a device.
            os.environ["CUDA_VISIBLE_DEVICES"]=""
            for attempt in range(2):
                record["attempts"]=attempt+1
                atom(out/"event_dispatch.json",dict(record,stage="cpu_study",utc=run.now()))
                try:
                    run.controller(out,run.OLD,run.TRAIN_PUBLIC,run.DEV_PUBLIC)
                    break
                except OSError as exc:
                    if attempt or exc.errno not in RETRY_ERRNOS: raise
                    atom(out/"recovery1.json",dict(error=repr(exc),utc=run.now(),scope="same bound data and weights"))
                    time.sleep(5)
            from publish_native_joint_evidence import publish
            publish(out)
            record["status"]="complete"
        except Exception as exc:
            record.update(status="stopped",error=repr(exc))
            raise
        finally:
            atom(out/"event_final.json",dict(record,end=run.now()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path)
    p.add_argument("old_pid",type=int);p.add_argument("dev_pid",type=int)
    a=p.parse_args();launch(a.run.resolve(),a.old_pid,a.dev_pid)
