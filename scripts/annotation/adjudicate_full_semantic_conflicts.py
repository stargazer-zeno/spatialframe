"""Final machine adjudication for questionful unresolved full-inventory records.

Usage: prepare --overlay OVERLAY --out RUN, then run --out RUN.  The adjudicator
sees anonymized prior machine judgments plus the original image/question.  A
separate blind verifier sees only the image/question.  A label is provisional
only when both return valid labels with the same semantic answer.  Candidate
answers are never placed in model-training inputs, machine provenance remains
explicit, and either call may preserve an unresolved result.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import json
import os
from pathlib import Path
import socket
import traceback

from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("repair", HERE / "repair_full_annotations.py")
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)
ENV = "/root/nas/spatialframe/.env"


def read(path):
    return json.loads(Path(path).read_text())


def compact_candidate(value, stage, digest):
    keys = ("status", "semantic_answer", "body_side", "limb_region", "target_visibility", "owner_description", "target_description", "head_direction", "near_far", "reason")
    return dict(stage=stage, source_sha256=digest, **{key: value.get(key) for key in keys if key in value})


def collect_candidates(sid, runs):
    candidates, seen = [], set()
    for run in runs:
        item = run / "items" / sid
        for stage in ("label", "verify", "resolve", "consensus_geometry"):
            path = item / (stage + ".json")
            if not path.exists():
                continue
            record = read(path)
            value = record.get("value")
            if record.get("status") != "ok" or not isinstance(value, dict):
                continue
            digest = sha256(path)
            if digest in seen:
                continue
            seen.add(digest)
            candidates.append(compact_candidate(value, stage, digest))
    return candidates


def pixel_prompt(width, height, adjudication=False):
    prefix = "Act as a final visual annotation adjudicator. Inspect the image yourself; candidate judgments are fallible machine proposals, not truth. Resolve only when visual evidence is sufficient. " if adjudication else "Make a fresh independent visual judgment without access to prior candidate answers. "
    prompt = core.LABEL_PROMPT.replace("All coordinates normalized 0..1000.", f"All coordinates are PIXELS of the supplied {width} by {height} image, not normalized.")
    prompt = prefix + prompt + "\n" + repair.LABEL_FIX.split("All label geometry")[0]
    return prompt + f'\nReturn coordinate_space="pixel", image_size=[{width},{height}]. Every x is in [0,{width}], every y in [0,{height}]. Return uncertain rather than guessing.'


def prepare(args):
    overlay = Path(args.overlay).resolve();out = Path(args.out).resolve()
    assert not out.exists(), "preserve prior runs"
    summary = read(overlay / "summary.json");base = Path(summary["base"]);data = Path(read(base / "config.json")["data"])
    inventory = {row["id"]: row for row in read_jsonl(data / "inventory.jsonl")}
    label_runs = [Path(state["run"]) for state in summary["overlay_states"] if state["kind"] == "labels"]
    label_runs += [base, Path(summary["repair"])]
    queue=[];blank=0
    for review in read_jsonl(overlay / "review_bindings.jsonl"):
        if review["annotation_status"] != "unresolved":continue
        annotation_path=Path(review["annotation_path"]);annotation=read(annotation_path);row=inventory[review["id"]]
        question=row["question"] or annotation.get("question","")
        if not question.strip():blank+=1;continue
        candidates=collect_candidates(row["id"],label_runs)
        votes=Counter(x.get("semantic_answer") for x in candidates if x.get("status")=="ok" and x.get("semantic_answer"))
        if not votes:stratum="no_valid_candidate"
        elif sum(votes.values())==1:stratum="one_valid_candidate"
        elif len(votes)>1 and sum(count==max(votes.values()) for count in votes.values())>1:stratum="tied_candidates"
        elif len(votes)>1:stratum="majority_with_dissent"
        else:stratum="unanimous_candidates"
        public={k:row[k] for k in ("id","image","image_sha256","width","height","category","options")};public["question"]=question
        queue.append(public | dict(candidate_judgments=candidates,candidate_vote_counts=dict(votes),candidate_stratum=stratum,prior_annotation=str(annotation_path),prior_annotation_sha256=sha256(annotation_path)))
    assert len(queue)==len({row["id"] for row in queue}) and len(queue)+blank==summary["annotation_status"]["unresolved"]
    if args.stratified_smoke:
        selected=[];counts=Counter()
        for row in queue:
            if counts[row["candidate_stratum"]]<2:selected.append(row);counts[row["candidate_stratum"]]+=1
        queue=selected
    if args.limit is not None:
        assert args.limit>0;queue=queue[:args.limit]
    out.mkdir(parents=True);core.jsonl(out/"queue.jsonl",queue);env=core.load_config(ENV)
    bindings={str(Path(__file__).resolve()):sha256(__file__),str(Path(repair.__file__).resolve()):sha256(repair.__file__),str(Path(core.__file__).resolve()):sha256(core.__file__)}
    core.atom(out/"config.json",dict(created=core.now(),host=socket.gethostname(),source=str(base.resolve()),parent_overlay=str(overlay),parent_summary_sha256=sha256(overlay/"summary.json"),queue_sha256=sha256(out/"queue.jsonl"),queue_count=len(queue),excluded_questionless=blank,limit=args.limit,stratified_smoke=args.stratified_smoke,model=env["VLM_MODEL"],base_url=env["VLM_BASE_URL"],workers=4,candidate_answers_exposed_to_adjudicator=True,candidate_answers_exposed_to_blind_verifier=False,acceptance="valid adjudicator and blind verifier labels with identical semantic_answer",accepted=False,training=False,code_bindings=bindings))
    for path in map(Path,bindings):(out/(path.name+".snapshot")).write_bytes(path.read_bytes())
    print(json.dumps(dict(out=str(out),queue=len(queue),excluded_questionless=blank),ensure_ascii=False),flush=True)


def run(out):
    out=out.resolve();cfg=read(out/"config.json");env=core.load_config(ENV)
    assert cfg["model"]==env["VLM_MODEL"] and cfg["base_url"]==env["VLM_BASE_URL"] and sha256(out/"queue.jsonl")==cfg["queue_sha256"] and sha256(Path(cfg["parent_overlay"])/"summary.json")==cfg["parent_summary_sha256"]
    for path,digest in cfg["code_bindings"].items():assert sha256(path)==digest
    rows=read_jsonl(out/"queue.jsonl");api=repair.TransportApi(env,out);done=[];pending=[]
    for row in rows:
        path=out/"items"/row["id"]/"annotation.json";(done if path.exists() else pending).append(read(path) if path.exists() else row)
    def status(state,error=None):core.atom(out/"labels_status.json",dict(status=state,updated=core.now(),total=len(rows),completed=len(done),outcomes=Counter(x["status"] for x in done),host=socket.gethostname(),pid=os.getpid(),error=error))
    def parse(response,width,height,packet):
        if response.get("status")!="ok":return None
        try:
            value=repair.label_pixels_to_normalized(response["value"],width,height);core.validate_label(value,packet)
            return value if value.get("status")=="ok" else None
        except (AssertionError,KeyError,TypeError,ValueError):return None
    def annotate(row):
        assert sha256(row["image"])==row["image_sha256"]
        key=row["id"];_,width,height=repair.transport_image(row["image"],out/"transport_images");packet={k:row[k] for k in ("id","image","image_sha256","question","options","category")}
        adjudication_input=json.dumps(dict(question=row["question"],options=row["options"],category=row["category"],candidate_judgments=row["candidate_judgments"]),ensure_ascii=False)
        adjudication=api.call(key,"semantic_adjudication",packet,pixel_prompt(width,height,True),text=adjudication_input)
        blind=api.call(key,"semantic_blind_verify",packet,pixel_prompt(width,height,False))
        av=parse(adjudication,width,height,packet);bv=parse(blind,width,height,packet);label=None
        if av is None or bv is None:reason="adjudication_or_blind_verifier_not_valid"
        elif av["semantic_answer"]!=bv["semantic_answer"]:reason="adjudication_blind_semantic_disagreement"
        else:label=av;reason="machine_adjudication_matches_independent_blind_verifier"
        annotation=dict(id=key,status="provisional" if label else "unresolved",reason=reason,label=label,question=row["question"],candidate_judgment_count=len(row["candidate_judgments"]),candidate_judgment_bindings=[x["source_sha256"] for x in row["candidate_judgments"]],prior_annotation_sha256=row["prior_annotation_sha256"],candidate_answers_exposed_to_adjudicator=True,candidate_answers_exposed_to_blind_verifier=False,human_review=None,evidence_verified=False)
        core.atom(out/"items"/key/"annotation.json",annotation);return annotation
    with core.exclusive(out):
        status("running")
        try:
            with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
                futures=[pool.submit(annotate,row) for row in pending]
                for future in as_completed(futures):done.append(future.result());status("running")
        except Exception:api.stop.set();status("failed",traceback.format_exc());raise
        status("complete")


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare");prep.add_argument("--overlay",required=True);prep.add_argument("--out",required=True);prep.add_argument("--limit",type=int);prep.add_argument("--stratified-smoke",action="store_true")
    execute=sub.add_parser("run");execute.add_argument("--out",required=True)
    args=parser.parse_args();prepare(args) if args.command=="prepare" else run(Path(args.out))


if __name__=="__main__":main()
