"""Blind API acceptance for candidate release tables. Run with CANDIDATE RUN.

Review one frozen source per consecutive 20 in each category, including tails.
Expand a group upon disagreement. Save independent replies and exclusion IDs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256
from repair_full_annotations import TransportApi


PROMPT = """Independently solve each supplied question using the image. Interpret anatomical
side from the subject's own perspective and screen side from the viewer's perspective.
For four-option animal questions combine anatomical side with front or hind as asked.
Return JSON {"answers":["left"]} in question order. Allowed values: left, right,
left_front, right_front, left_hind, right_hind, unknown. Use unknown if ambiguous,
visually unsupported, or if the question identifies the answer itself."""


def audit(folder, run):
    inputs = {r["question_id"]: r for category in ("human", "animal")
              for r in read_jsonl(folder / (category + "_inputs.jsonl"))}
    labels = {r["question_id"]: r["semantic_answer"] for r in read_jsonl(folder / "supervision.jsonl")}
    sources = read_jsonl(folder / "sources.jsonl")
    cfg = core.load_config(core.ENV)
    run.mkdir(exist_ok=True, parents=True)
    api = TransportApi(cfg, run)
    groups = []
    rng = random.Random(20260920)
    for category in ("human", "animal"):
        subset = [r for r in sources if r["category"] == category]
        for start in range(0,len(subset),20):
            members = subset[start:start+20]
            groups.append((rng.choice(members),members))
    binding = dict(manifest_sha256=sha256(folder/"manifest.json"), prompt=PROMPT,
                   model=cfg["VLM_MODEL"], base_url=cfg["VLM_BASE_URL"], source_sha256=sha256(__file__),
                   seed=20260920, samples=[r["source_id"] for r,_ in groups])
    def check(source):
        qids=source["question_ids"]
        public=[dict(question=inputs[k]["question"],options=inputs[k].get("options",[])) for k in qids]
        assert sha256(source["image"]) == source["image_sha256"]
        reply=api.call(source["source_id"],"blind_acceptance",source,PROMPT,text=json.dumps(public,ensure_ascii=False))
        if reply["status"]!="ok":
            raise RuntimeError("API request failed for "+source["source_id"])
        answers=reply["value"].get("answers") if isinstance(reply["value"],dict) else None
        return dict(source_id=source["source_id"],question_ids=qids,answers=answers,
                    agrees=answers==[labels[k] for k in qids],response_binding=reply["binding"])
    with core.exclusive(run), ThreadPoolExecutor(max_workers=4) as pool:
        config=run/"protocol.json"
        if config.exists():
            assert json.loads(config.read_text())==binding
        else:
            core.atom(config,binding)
        records=[]
        for result in pool.map(check,[r for r,_ in groups]):
            records.append(result)
            core.atom(run/"status.json",dict(phase="sample",completed=len(records),total=len(groups)))
        follow=[r for result,(sample,members) in zip(records,groups) if not result["agrees"]
                for r in members if r!=sample]
        for i,result in enumerate(pool.map(check,follow),1):
            records.append(result)
            core.atom(run/"status.json",dict(phase="expanded",completed=i,total=len(follow)))
        core.jsonl(run/"decisions.jsonl",records)
        core.atom(run/"status.json",dict(phase="complete",sampled=len(groups),expanded=len(follow),
                  excluded=[r["source_id"] for r in records if not r["agrees"]],
                  decisions_sha256=sha256(run/"decisions.jsonl"),evidence_verified=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    audit(args.candidate.resolve(),args.run.resolve())
