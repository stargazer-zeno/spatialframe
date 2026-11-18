"""Build NAS release tables from the reviewed snapshot, last retry and reconciled observations.

Usage: run in the task checkout with the new output directory as sole argument.
The inventory determines split membership and every retained or excluded source.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import tempfile

from audit_full_candidate_inputs import eligible, forbidden_paths
from mirrorframe.io import read_jsonl, sha256
from mirrorframe.pipeline_full import atom, jsonl


def build(out):
    root = Path("artifacts/pipeline_full_v1/repair_v2")
    parent = root / "final_human_review_20261118T0140Z"
    retry = root / "last_retry_compiled_v1"
    run = Path("artifacts/runs/20261118T024526Z_pengxingchen-91_final_annotation_retry_v1")
    inventory_path = Path("data/annotations/pipeline_full_v1/inventory.jsonl")
    isolation = json.loads(Path("artifacts/pipeline_full_v1/inventory_audit/audit.json").read_text())
    assert sha256(inventory_path) == isolation["inventory_sha256"]
    inventory = read_jsonl(inventory_path)
    blocked = set(isolation["training_exclusion_ids"])
    reviews = {r["id"]:r for r in read_jsonl(parent/"review_bindings.jsonl")}
    retried = {r["id"]:r for r in read_jsonl(retry/"dispositions.jsonl")}
    findings = {}
    for folder, pattern in [("assistant_review_v1","batch*labels.jsonl"),("revised_label_review_v1","batch*.jsonl")]:
        for path in sorted((root/folder).glob(pattern)):
            for row in read_jsonl(path):
                findings[row["id"],row.get("annotation_sha256")] = row.get("outcome")
    inputs = read_jsonl(parent/"inputs_provisional.jsonl") + read_jsonl(retry/"inputs.jsonl")
    labels = read_jsonl(parent/"supervision_provisional.jsonl") + read_jsonl(retry/"supervision.jsonl")
    obs = read_jsonl(root/"last_retry_observations_v1/observations.jsonl")
    by_label = {r["question_id"]:r for r in labels}
    by_obs = {r["question_id"]:r for r in obs}
    assert len(inputs)==len(by_label)==len(by_obs)==len(set(r["question_id"] for r in inputs))
    assert {r["question_id"] for r in inputs} == set(by_label) == set(by_obs)
    inherited = {q["input"]["question_id"]:s["id"] for s in inventory for q in s.get("reuse",[])}
    grouped = defaultdict(list)
    for q in inputs:
        grouped[inherited.get(q["question_id"],q["pair_id"])].append(q)
    assert set(grouped) <= {s["id"] for s in inventory}
    tables = defaultdict(list)
    for s in inventory:
        sid = s["id"]
        qs = grouped.get(sid, [])
        review = reviews[sid]
        ann = review["annotation_path"]
        if sid in retried:
            ann = str(run/"items"/sid/"annotation.json")
        digest = retried[sid]["annotation_sha256"] if sid in retried else review["bindings"].get(ann)
        finding = findings.get((sid,digest))
        reason = None
        if not qs:
            reason = retried.get(sid,{}).get("reason") or review["annotation_status"]+"_without_compiled_question"
        elif s["split"]=="train" and not eligible(s,blocked):
            reason = "training_split_exclusion"
        elif finding and finding not in ("visual_label_consistent","review_consistent"):
            reason = "open_review_"+finding
        elif sid == "ext_59c91267bca0ee37a0fd":
            reason = "screen_position_in_question"
        if reason:
            tables["excluded"].append(dict(source_id=sid,reason=reason))
            continue
        assert sha256(s["image"])==s["image_sha256"]
        if s["category"]=="human":
            assert len(qs)==2 and {q["frame"] for q in qs}=={"body","screen"}
        for q in qs:
            qid=q["question_id"]
            assert q["image_sha256"]==s["image_sha256"] and not forbidden_paths(q)
            tables[s["category"]+"_inputs"].append(dict(q,split=s["split"],source_group=s["component"]))
            tables["supervision"].append(by_label[qid])
            tables["observations"].append(by_obs[qid])
        tables["sources"].append(dict(source_id=sid,category=s["category"],split=s["split"],
              source_group=s["component"],image=s["image"],image_sha256=s["image_sha256"],
              question_ids=[q["question_id"] for q in qs],annotation=ann,annotation_sha256=digest,
              historical_exposure=s["historical_exposure"],provenance=review["annotation_status"] if sid not in retried else "api_last_retry"))
    assert len(tables["sources"])+len(tables["excluded"])==len(inventory)
    assert not out.exists()
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=".building-",dir=out.parent))
    for name, rows in tables.items():
        jsonl(tmp/(name+".jsonl"),rows)
    manifest=dict(inventory=len(inventory),counts={k:len(v) for k,v in tables.items()},
                  split_images=Counter(s["split"] for s in tables["sources"]),
                  observations=Counter(r["status"] for r in tables["observations"]),
                  bindings={p.name:sha256(p) for p in sorted(tmp.glob("*.jsonl"))},
                  evidence_verified=False)
    atom(tmp/"manifest.json",manifest)
    tmp.rename(out)
    print(json.dumps(manifest,ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    build(parser.parse_args().output)
