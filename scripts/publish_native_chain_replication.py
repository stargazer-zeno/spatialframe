"""Publish a completed independent-chain run on its dedicated Git research branch.

Run with an absolute RUN after the controller and its complete unittest finish.
Replay the report, quote the compact TSV without changing its cells, and record
separate NAS/publication checksums with the raw predictions and trained heads. Update the existing progress page and push only this research branch.
"""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import subprocess

import native_chain_analysis as analysis
from native_chain_scores import SEEDS, check, load, sha
from report_semantic_gain import _write
from run_native_chain_replication import now

BRANCH="research/native-chain-replication-20261125"
DEST=Path("reports/native_chain_replication_v1")
HEADING="## 三条独立训练链的开发验收已完成"


def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()


def write_json(path,obj):
    _write(path,(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())


def export_questions(source, destination):
    """Publish a cell-identical TSV with quoted empty fields; keep the NAS table intact."""
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream, delimiter="\t", strict=True))
    output = io.StringIO(newline="")
    csv.writer(output, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_ALL).writerows(rows)
    _write(destination, output.getvalue().encode("utf-8"))
    with destination.open(encoding="utf-8", newline="") as stream:
        check(list(csv.reader(stream, delimiter="\t", strict=True)) == rows, "Published TSV changed cells")
    return dict(source_sha256=sha(source), published_sha256=sha(destination), data_rows=len(rows)-1)


def publish(run):
    check(git("branch","--show-current")==BRANCH,"Wrong publishing branch")
    check(load(run/"status.json")["status"]=="complete","Computation is incomplete")
    tests=(run/"final_unittest.log").read_text()
    check("\nOK\n" in tests[-150:] and "Ran " in tests[-150:],"Unverified final unittest")
    summary=analysis.final_report(run)
    DEST.mkdir(parents=True,exist_ok=True)
    for name in ("README.md","metrics.json"):
        _write(DEST/name,(run/"delivery"/name).read_bytes())
    table = export_questions(run/"delivery"/"dev_questions.tsv", DEST/"dev_questions.tsv")
    for name in ("protocol.json","all_chains_frozen.json","predictions_frozen.json",
                 "train_score_identities.json","dev_score_identities.json"):
        _write(DEST/name,(run/name).read_bytes())
    files={}
    for seed in SEEDS:
        loc=run/str(seed)
        dest=DEST/str(seed)
        dest.mkdir(exist_ok=True)
        for name in ("policy.json","chain_freeze.json","dev_binding.json"):
            _write(dest/name,(loc/name).read_bytes())
        _write(dest/"dev_predictions.json.gz",gzip.compress((loc/"dev_predictions.json").read_bytes(),mtime=0))
        for method in ("CE","RL"):
            for name in ("head.json","replay.json"):
                _write(dest/(method+"_"+name),(loc/method/name).read_bytes())
        files[str(seed)]={name:sha(loc/name) for name in ("train_features.json","scores/train_freeze.json","scores/dev_freeze.json",
                        "dev_predictions.json","RL/trace.jsonl.gz","CE/trace.jsonl.gz")}
    write_json(DEST/"resources.json",dict(run=str(run),upstream=load(run/"protocol.json")["weights"]["upstream"],
                  raw_files=files,unittest_sha256=sha(run/"final_unittest.log"),unittest_summary=tests.strip().splitlines()[-3:],
                  report_sha256=sha(DEST/"metrics.json"), dev_questions_tsv=table))
    doc=Path("docs/progress.md")
    body=doc.read_text()
    if HEADING not in body:
        parts=body.split("\n\n",2)
        counts=[summary["seeds"][str(seed)]["groups"]["all"]["correct"] for seed in SEEDS]
        result="；".join(name+" "+"/".join(str(r[key]) for r in counts) for key,name in
                        [("base","BASE"),("single","原序 SFT"),("direct","同读出原图"),("agent","显式 Agent"),("RL","RL"),("CE","匹配监督")])
        status="达到" if summary["stable_with_attributable_tool"] else "未达到"
        section=HEADING+"\n\n556 道历史开发原题、三个独立上游种子的正确数为 "+result+"。综合判据"+status+"，详细来源组区间、每类纠错与致错见[完整报告](../reports/native_chain_replication_v1/README.md)。实验已收口，没有新增调参。\n\n"
        doc.write_text(parts[0]+"\n\n"+parts[1]+"\n\n"+section+parts[2])
    plan=Path("docs/implementation_plan.md")
    end="独立训练链三种子复验已收口，"
    text=plan.read_text()
    if end not in text:
        parts=text.split("\n\n",2)
        plan.write_text(parts[0]+"\n\n"+parts[1]+"\n\n"+end+"三个配置的冻结结果和开发判据已在[逐题结果](../reports/native_chain_replication_v1/README.md)登记；当前分支停止本轮计算。\n\n"+parts[2])
    paths=[str(DEST),str(doc),str(plan)]
    subprocess.run(["git","add","--",*paths],check=True)
    subprocess.run(["git","diff","--cached","--check","--",*paths],check=True)
    if subprocess.run(["git","diff","--cached","--quiet","--",*paths]).returncode:
        subprocess.run(["git","commit","--only","-m","Publish all three independent source-matched training chains","--",*paths],check=True)
    head=git("rev-parse","HEAD")
    subprocess.run(["git","push","origin","HEAD:refs/heads/"+BRANCH],check=True,timeout=300)
    remote=git("ls-remote","--heads","origin",BRANCH).split()[0]
    check(head==remote,"Published SHA differs")
    from mirrorframe.pipeline_full import atom
    atom(run/"published.json",dict(branch=BRANCH,sha=head,remote_sha=remote,published=now()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path)
    publish(p.parse_args().run.resolve())
