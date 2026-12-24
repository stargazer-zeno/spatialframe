"""Attach downstream scoring to a specific upstream SFT completion using a Linux process handle.

Start in tmux with RUN VIEWS UPSTREAM CONTROLLER_PID. The event has a 12-hour
deadline and allocates no GPU. On upstream exit it verifies completion and all
three weight identities, then allows up to 60 seconds to find one idle GPU.
Receipts preserve process start ticks, exact command, outcome, and child status.
"""
import argparse
import ctypes
import fcntl
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import time

from mirrorframe.overlay_diagnostic import free_gpus
from mirrorframe.pipeline_full import atom
from native_chain_scores import check, freeze_adapters, load, sha
from run_native_chain_replication import FILES, ROOT, now

EVENT_SECONDS = 12*3600
GPU_SECONDS = 60


def identity(pid):
    proc=Path("/proc")/str(pid)
    args=[s.decode() for s in (proc/"cmdline").read_bytes().split(b"\0") if s]
    tail=(proc/"stat").read_text().rsplit(")",1)[1].split()
    return dict(pid=pid,start_ticks=int(tail[19]),args=args,boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def open_pid(pid):
    if hasattr(os,"pidfd_open"):
        return os.pidfd_open(pid)
    lib=ctypes.CDLL(None,use_errno=True)
    if hasattr(lib, "pidfd_open"):
        fd=lib.pidfd_open(pid,0)
    elif sys.platform == "linux" and os.uname().machine == "x86_64" and ctypes.sizeof(ctypes.c_void_p) == 8:
        # Linux x86-64 __NR_pidfd_open. Older glibc and some Conda builds
        # lack the wrapper even on kernels supporting the same pidfd API.
        fd=lib.syscall(ctypes.c_long(434), ctypes.c_int(pid), ctypes.c_uint(0))
    else:
        raise NotImplementedError("pidfd_open requires a supported Linux ABI")
    if fd<0:
        error=ctypes.get_errno()
        raise OSError(error,os.strerror(error))
    return fd


def validate_owner(record,upstream):
    args=record["args"]
    check(len(args)>=4 and Path(args[-3]).name=="run_native_sft_seeds.py" and args[-2]=="controller" and
          Path(args[-1]).resolve()==upstream, "PID does not own the registered upstream training run")
    status=load(upstream/"status.json")
    check(status.get("status")=="running" and status.get("controller")==record["pid"] and
          status.get("host")==socket.gethostname(),"Upstream controller/host mismatch")


def wait_upstream(run,upstream,pid):
    state=load(upstream/"status.json")
    if state.get("status")=="complete":
        return dict(already_complete=True)
    first=identity(pid)
    validate_owner(first,upstream)
    fd=open_pid(pid)
    try:
        check(identity(pid)==first,"Controller replaced before pidfd acquisition")
        poll=select.poll()
        poll.register(fd,select.POLLIN)
        atom(run/"handoff_waiting.json",dict(status="waiting_upstream",owner=first,upstream=str(upstream),event_pid=os.getpid(),
                                            attached=now(),timeout_seconds=EVENT_SECONDS))
        check(bool(poll.poll(EVENT_SECONDS*1000)), "Upstream event deadline reached")
    finally:
        os.close(fd)
    return first


def idle_once():
    free,_=free_gpus()
    active=set(subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True).splitlines())
    return [uid for _,uid in free if uid not in active]


def run_event(run,views,upstream,pid):
    check(run.is_dir() and (run/"cpu_smoke/receipt.json").is_file(),"CPU smoke must complete before event attachment")
    with (run/"handoff.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepared=load(run/"preparation.json")
        check(prepared["code"]=={f:sha(ROOT/f) for f in FILES} and prepared["views"]==str(views),"Changed scoring source or assets")
        receipt=dict(host=socket.gethostname(),event_pid=os.getpid(),upstream=str(upstream),run=str(run),
                     smoke_sha256=sha(run/"cpu_smoke/receipt.json"),event_source=sha(Path(__file__)),started=now())
        cmd=[sys.executable,str(ROOT/"scripts/run_native_chain_replication.py"),"run",str(run),str(views),"--upstream",str(upstream)]
        try:
            receipt["owner"]=wait_upstream(run,upstream,pid)
            weights=freeze_adapters(upstream)
            receipt["upstream_freeze"]=weights["freeze_sha256"]
            receipt["adapters"]={str(r["seed"]):r["sha256"] for r in weights["adapters"]}
            end=time.monotonic()+GPU_SECONDS
            while True:
                idle=idle_once()
                if idle: break
                remaining=end-time.monotonic()
                check(remaining>0,"No idle GPU within 60 seconds; exit without waiter")
                time.sleep(min(5,remaining))
            receipt["available_before_dispatch"]=idle
            receipt["cmd"]=cmd
            with (run/"handoff_controller.log").open("a") as out:
                child=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT)
                receipt.update(child_pid=child.pid,dispatched=now(),status="downstream_running")
                atom(run/"handoff.json",receipt)
                code=child.wait()
            receipt["exit_code"]=code
            check(code==0 and load(run/"status.json").get("status")=="complete","Downstream did not finish; inspect child receipts")
            receipt["scientific_status"]="complete"
            from publish_native_chain_replication import publish
            publish(run)
            receipt["published"]=load(run/"published.json")
            receipt["status"]="complete"
        except Exception as exc:
            receipt.update(status="stopped",error=repr(exc))
            raise
        finally:
            receipt["finished"]=now()
            atom(run/"handoff.json",receipt)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("views",type=Path)
    parser.add_argument("upstream",type=Path)
    parser.add_argument("controller_pid",type=int)
    a=parser.parse_args()
    run_event(a.run.resolve(),a.views.resolve(),a.upstream.resolve(),a.controller_pid)
