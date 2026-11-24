"""Publish compact enhanced-evidence reports after the independent CPU study completes.

Run against the completed NAS directory. Regrade frozen predictions, retain all six head
receipts, verify the final unittest, and push only this study's own research branch.
"""
import argparse
import gzip
from pathlib import Path
import subprocess

from mirrorframe.pipeline_full import atom
from native_chain_scores import SEEDS, check, load, sha
from publish_native_chain_replication import git,write_json
from report_semantic_gain import _write
from report_native_joint_evidence import report
from run_native_joint_evidence import now

BRANCH="research/native-joint-evidence-20261125"
DEST=Path("reports/native_joint_evidence_v1")


def publish(out):
    check(git("branch","--show-current")==BRANCH,"Unexpected publication branch")
    state=load(out/"status.json")
    tests=(out/"final_unittest.log").read_text()
    check((state["status"],state["stage"])==("complete","unittest") and "Ran " in tests[-150:] and "\nOK\n" in tests[-150:],
          "Study or complete unittest unfinished")
    metrics=report(out)
    DEST.mkdir(parents=True,exist_ok=True)
    for name in ("README.md","metrics.json","dev_questions.tsv"):
        _write(DEST/name,(out/"delivery"/name).read_bytes())
    for name in ("protocol.json","study_freeze.json","public_dev_freeze.json","heads_freeze.json","blind_freeze.json"):
        _write(DEST/name,(out/name).read_bytes())
    external={}
    for s in SEEDS:
        src=out/str(s);dest=DEST/str(s);dest.mkdir(exist_ok=True)
        _write(dest/"chain_freeze.json",(src/"chain_freeze.json").read_bytes())
        _write(dest/"dev_predictions.json.gz",gzip.compress((src/"dev_predictions.json").read_bytes(),mtime=0))
        external[str(s)]={filename:sha(src/filename) for filename in ("train_features.json","RL/trace.jsonl.gz","CE/trace.jsonl.gz","dev_predictions.json")}
        for m in ("RL","CE"):
            for name in ("head.json","replay.json"):
                _write(dest/(m+"_"+name),(src/m/name).read_bytes())
    write_json(DEST/"resources.json",dict(run=str(out),external=external,tests_sha256=sha(out/"final_unittest.log"),
          preparation=sha(out/"protocol.json"),test_summary=tests.strip().splitlines()[-3:],frozen_blind=sha(out/"blind_freeze.json")))
    doc=Path("docs/progress.md");plan=Path("docs/implementation_plan.md")
    head="## 人物姿态与动物足端的三条增强完整链已交付"
    if head not in doc.read_text():
        counts=[metrics["seeds"][str(s)]["all"]["correct"] for s in SEEDS]
        scores="；".join(label+" "+"/".join(str(c[k]) for c in counts) for k,label in [("single","原序 SFT"),("old_agent","旧 Agent"),("agent","增强 Agent"),("RL","RL"),("CE","匹配 CE")])
        pieces=doc.read_text().split("\n\n",2)
        text=head+"\n\n三次独立训练在全部 556 道历史开发原题上的整数成绩为 "+scores+"。稳定性判据和各层纠错/致错见[来源配对报告](../reports/native_joint_evidence_v1/README.md)。已封存，没有额外候选或搜索。\n\n"
        doc.write_text(pieces[0]+"\n\n"+pieces[1]+"\n\n"+text+pieces[2])
    done="增强证据完整链正式实验已结束。"
    if done not in plan.read_text():
        pieces=plan.read_text().split("\n\n",2)
        plan.write_text(pieces[0]+"\n\n"+pieces[1]+"\n\n"+done+"完整数据、原登记旧结果和所有配对控制见[最终报告](../reports/native_joint_evidence_v1/README.md)。\n\n"+pieces[2])
    paths=[str(DEST),str(doc),str(plan)]
    subprocess.run(["git","add","--",*paths],check=True)
    subprocess.run(["git","diff","--cached","--check","--",*paths],check=True)
    if subprocess.run(["git","diff","--cached","--quiet","--",*paths]).returncode:
        subprocess.run(["git","commit","--only","-m","Publish frozen three-seed joint anatomical evidence study","--",*paths],check=True)
    head=git("rev-parse","HEAD")
    subprocess.run(["git","push","origin","HEAD:refs/heads/"+BRANCH],check=True,timeout=300)
    remote=git("ls-remote","--heads","origin",BRANCH).split()[0]
    check(head==remote,"Published remote SHA differs")
    atom(out/"published.json",dict(branch=BRANCH,sha=head,remote_sha=remote,utc=now()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path)
    publish(p.parse_args().run.resolve())
