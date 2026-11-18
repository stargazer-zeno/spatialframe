"""Publish release tables and local viewer after blind API acceptance.

Usage: publish_full_release.py CANDIDATE ACCEPTANCE_RUN NEW_RELEASE.
Reconstruct the fixed review and expansion lists and check raw API responses.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import tempfile

from mirrorframe.io import read_jsonl, sha256
from mirrorframe.pipeline_full import atom, jsonl
from render_full_release import render


def read(path):
    return json.loads(path.read_text())


def publish(candidate, run, dest):
    assert not dest.exists()
    manifest = read(candidate / "manifest.json")
    protocol = read(run / "protocol.json")
    state = read(run / "status.json")
    assert state["phase"] == "complete"
    assert protocol["manifest_sha256"] == sha256(candidate / "manifest.json")
    assert state["decisions_sha256"] == sha256(run / "decisions.jsonl")
    tables = {}
    for name, digest in manifest["bindings"].items():
        assert sha256(candidate / name) == digest
        tables[Path(name).stem] = read_jsonl(candidate / name)
    sources = tables["sources"]
    gold = {r["question_id"]: r["semantic_answer"] for r in tables["supervision"]}
    rows = read_jsonl(run / "decisions.jsonl")
    decisions = {r["source_id"]: r for r in rows}
    assert len(decisions) == len(rows)
    rng = random.Random(protocol["seed"])
    samples, expanded, rejected = [], [], set()
    for category in ("human", "animal"):
        subset = [s for s in sources if s["category"] == category]
        for start in range(0,len(subset),20):
            group = subset[start:start+20]
            sample = rng.choice(group)["source_id"]
            samples.append(sample)
            required = group if not decisions[sample]["agrees"] else [s for s in group if s["source_id"] == sample]
            for s in required:
                sid = s["source_id"]
                if sid != sample:
                    expanded.append(sid)
                record = decisions[sid]
                response = read(run/"items"/sid/"blind_acceptance.json")
                assert response["status"] == "ok" and response["binding"] == record["response_binding"]
                assert record["question_ids"] == s["question_ids"]
                answers = response["value"].get("answers") if isinstance(response["value"],dict) else None
                agrees = answers == [gold[q] for q in s["question_ids"]]
                assert record["answers"] == answers and record["agrees"] is agrees
                if not agrees:
                    rejected.add(sid)
    assert samples == protocol["samples"] and len(samples) == state["sampled"]
    assert len(expanded) == state["expanded"] and set(samples+expanded) == set(decisions)
    assert rejected == set(state["excluded"])
    splits = defaultdict(set)
    for source in sources:
        splits[source["source_group"]].add(source["split"])
    mixed = {s["source_id"] for s in sources if len(splits[s["source_group"]])>1}
    removed_sources = rejected | mixed
    removed = {q for s in sources if s["source_id"] in removed_sources for q in s["question_ids"]}
    tables["sources"] = [s for s in sources if s["source_id"] not in removed_sources]
    tables["excluded"].extend(dict(source_id=s,reason="final_blind_review_disagreement") for s in sorted(rejected))
    tables["excluded"].extend(dict(source_id=s,reason="cross_split_source_group") for s in sorted(mixed-rejected))
    for name in ("human_inputs","animal_inputs","supervision","observations"):
        tables[name] = [r for r in tables[name] if r["question_id"] not in removed]
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp = Path(tempfile.mkdtemp(prefix=".publishing-",dir=dest.parent))
    for name, data in tables.items():
        jsonl(tmp/(name+".jsonl"),data)
    input_tokens = output_tokens = 0
    for sid in decisions:
        for attempt in (run/"items"/sid/"blind_acceptance_attempts").glob("*.json"):
            usage = read(attempt).get("raw",{}).get("usage",{})
            input_tokens += usage.get("prompt_tokens",0)
            output_tokens += usage.get("completion_tokens",0)
    final = dict(manifest,counts={k:len(v) for k,v in tables.items()},
                 split_images=Counter(s["split"] for s in tables["sources"]),cross_split_quarantine=sorted(mixed),
                 observations=Counter(r["status"] for r in tables["observations"]),
                 bindings={p.name:sha256(p) for p in tmp.glob("*.jsonl")},
                 acceptance=dict(run=str(run.resolve()),model=protocol["model"],sampled=len(samples),
                                 expanded=len(expanded),excluded=len(rejected),input_tokens=input_tokens,
                                 output_tokens=output_tokens,decisions_sha256=state["decisions_sha256"]))
    atom(tmp/"manifest.json",final)
    render(tmp)
    assert (tmp/"review.html").stat().st_size > 0
    (tmp/"README.md").write_text(
        "# 全库存视觉问答数据集\n\n"
        f"库存 {final['inventory']} 张，保留 {len(tables['sources'])} 张，共 {len(tables['supervision'])} 道题。"
        f"剔除 {len(tables['excluded'])} 张，逐图原因见 excluded.jsonl。\n\n"
        "人物和动物题分别读取 human_inputs.jsonl 和 animal_inputs.jsonl。按 question_id 连接 supervision.jsonl "
        "与 observations.jsonl。训练只读取 train 划分。动物原题成绩按 question_origin 区分。"
        "原图、观察图和源记录使用 NAS 路径。逐题浏览请打开 review.html。\n\n"
        f"第三方 API 固定抽查 {len(samples)} 张，扩查 {len(expanded)} 张。"
        f"本次验收记录的输入／输出 token 为 {input_tokens}／{output_tokens}。"
        "历史暴露和标注来源见 sources.jsonl，数据表校验值及验收记录见 manifest.json。\n")
    tmp.rename(dest)
    print(json.dumps(final,ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate","run","dest"):
        parser.add_argument(name,type=Path)
    publish(**vars(parser.parse_args()))
