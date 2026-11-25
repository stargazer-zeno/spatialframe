"""Wait on an existing detail probe PID, independently recount decisions and publish its train-only report.

Usage: python scripts/publish_native_detail_probe.py RUN PID. Runs without a GPU or SSH connection.
The report and failure receipts stay in the run directory even if GitHub is unreachable.
"""
import argparse
import gzip
import os
from pathlib import Path
import select
import subprocess

import numpy as np

from handoff_native_chain_replication import identity, open_pid
from eval_native_gain_gate import labels, immutable
from mirrorframe.pipeline_full import atom
from native_detail_probe import inputs
from native_chain_scores import SEEDS, check, load, sha
from report_semantic_gain import _bootstrap

BRANCH="research/native-joint-evidence-20261125"
DEST=Path("reports/native_detail_probe_v1")


def wait_for_probe(run,pid):
    state=lambda: load(run/"status.json").get("status")
    if state() in {"complete","failed"}:
        return
    fd=open_pid(pid)
    try:
        args=identity(pid)["args"]
        check(any(Path(arg).name=="native_detail_probe.py" for arg in args) and
              Path(args[-1]).resolve()==run and load(run/"owner.json")["pid"]==pid,"Wrong training process")
        poll=select.poll()
        poll.register(fd,select.POLLIN)
        atom(run/"publication_wait.json",dict(pid=pid,worker=os.getpid(),run=str(run)))
        check(bool(poll.poll(4*3600*1000)),"Probe completion wait timed out")
    finally:
        os.close(fd)


def publish(run):
    state=load(run/"status.json")
    check(state["status"]=="complete",str(state))
    rows=inputs()
    gold=labels("train",{r["id"]:len(r["options"]) for r in rows})
    metrics=load(run/"metrics.json")
    delta=[]
    text=["# 原图与目标细节的训练来源配对诊断","",
          "2247 道原题，2246 个来源。1845 道题取得细节图，其余 402 道沿用增强 Agent 原答。有关是否改答的判断使用五折来源留出。上游模型和增强 Agent 曾接触训练来源。","",
          "| 种子 | 增强 Agent | 总是采纳可用细节 | 选择性采纳 | 纠错 | 致错 |",
          "|---|---:|---:|---:|---:|---:|"]
    cost={}
    for seed in SEEDS:
        decisions=load(run/str(seed)/"held_decisions.json")
        check([r["id"] for r in decisions]==[r["id"] for r in rows],"Wrong evaluation identities")
        correct=np.array(["ABCD".index(gold[r["id"]]["answer"]) for r in decisions])
        base,detail,chosen=[np.array([r[k] for r in decisions]) for k in ("parent","detail","answer")]
        check(all(r["answer"]==(r["detail"] if r["use_detail"] else r["parent"]) for r in decisions),"Wrong decision")
        raw=(chosen==correct).astype(int)-(base==correct).astype(int)
        delta.append(raw)
        counts=[int(sum(base==correct)),int(sum(detail==correct)),int(sum(chosen==correct)),int(sum(raw==1)),int(sum(raw==-1))]
        saved=metrics["by_seed"][str(seed)]
        check(counts==[saved[k] for k in ("parent","always_detail","selective","corrected","harmed")],"Recount failed")
        text.append("| "+" | ".join(map(str,[seed,*counts]))+" |")
        cost[str(seed)]=load(run/str(seed)/"cost.json")
    paired=_bootstrap(rows,{"gain":np.mean(delta,axis=0)})["gain"]
    check(np.allclose(paired["ci95_pp"],metrics["source_paired"]["ci95_pp"]),"Source interval mismatch")
    signal=all(d.sum()>0 for d in delta) and paired["ci95_pp"][0]>0
    check(bool(signal)==metrics["train_signal"],"Wrong stage decision")
    lo,hi=paired["ci95_pp"]
    text+=["",f"选择性采纳的平均变化为 {paired['delta_pp']:+.2f} 个百分点，来源配对 95% 区间为 [{lo:+.2f}, {hi:+.2f}]。",
           f"相对旧联合裁剪，{metrics['magnified']} 张细节视图的目标显示尺寸变大，中位线性倍率为 {metrics['median_zoom']:.2f}。",
           "训练来源留出支持后续单独验证 RL。" if signal else "训练来源留出未达到登记的净纠错条件，本轮未启动 RL。",""]
    report="\n".join(text)
    (run/"README.md").write_text(report)
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/"README.md").write_text(report)
    for f in ("metrics.json","manifest.json"):
        immutable(DEST/f,load(run/f))
    for seed in SEEDS:
        source=run/str(seed)/"held_decisions.json"
        (DEST/f"{seed}_decisions.json.gz").write_bytes(gzip.compress(source.read_bytes(),mtime=0))
    immutable(DEST/"resources.json",dict(run=str(run),cost=cost,views_sha=sha(run/"views.json"),source_groups=2246,
              scores="RUN/SEED/ID.json",tests=sha(run/"delivery_tests.log")))
    for file,line in [("docs/progress.md","局部细节诊断已结束。"),("docs/implementation_plan.md","全图加局部训练来源诊断已交付。")]:
        path=Path(file)
        body=path.read_text()
        if line not in body:
            a,b,c=body.split("\n\n",2)
            path.write_text(a+"\n\n"+b+"\n\n"+line+"[正式复算结果](../reports/native_detail_probe_v1/README.md)已归档。\n\n"+c)
    paths=[str(DEST),"docs/progress.md","docs/implementation_plan.md"]
    check(subprocess.check_output(["git","branch","--show-current"],text=True).strip()==BRANCH,"Wrong Git branch")
    subprocess.run(["git","add","--",*paths],check=True)
    subprocess.run(["git","diff","--cached","--check","--",*paths],check=True)
    if subprocess.run(["git","diff","--cached","--quiet","--",*paths]).returncode==1:
        subprocess.run(["git","commit","--only","-m","Publish audited detail-view training diagnosis","--",*paths],check=True)
    subprocess.run(["git","push","origin","HEAD:refs/heads/"+BRANCH],check=True,timeout=180)
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    remote=subprocess.check_output(["git","ls-remote","--heads","origin",BRANCH],text=True,timeout=60).split()[0]
    check(head==remote,"Remote publication mismatch")
    atom(run/"published.json",dict(sha=head,remote=remote))


if __name__=="__main__":
    import sys
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("pid",type=int)
    a=p.parse_args()
    run=a.run.resolve()
    try:
        wait_for_probe(run,a.pid)
        with (run/"delivery_tests.log").open("w") as out:
            subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],stdout=out,stderr=subprocess.STDOUT,check=True)
        publish(run)
    except Exception as exc:
        atom(run/"publication_failure.json",dict(error=repr(exc)))
        raise
