"""Freeze experiment inventory and scorable native human prompts without model calls.

Run from the checkout with PYTHONPATH=src and a new output directory argument.
Reads the published release, source inventory, native benchmark and bound annotations.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile

from mirrorframe.io import read_jsonl, sha256
from mirrorframe.pipeline_full import atom, jsonl, norm_answer

RELEASE = Path("data/annotations/pipeline_full_release_v1")
INVENTORY = Path("data/annotations/pipeline_full_v1/inventory.jsonl")
BENCHMARK = Path("data/mirrorqa_dedup_v1/vqa_files/all.jsonl")


def original_key(image, question, options):
    return Path(image).name, question, tuple(options)


def prepare(output):
    manifest = json.loads((RELEASE / "manifest.json").read_text())
    for filename, digest in manifest["bindings"].items():
        assert sha256(RELEASE / filename) == digest
    verification = json.loads((RELEASE / "verification.json").read_text())
    assert verification["release_validation"]["manifest_sha256"] == sha256(RELEASE / "manifest.json")
    load = lambda name: read_jsonl(RELEASE / (name + ".jsonl"))
    inventory = {s["id"]: s for s in read_jsonl(INVENTORY)}
    native = defaultdict(list)
    for r in read_jsonl(BENCHMARK):
        native[original_key(r["image"], r["question"], r["options"])].append(r)
    sources, excluded = load("sources"), load("excluded")
    ids = [s["source_id"] for s in sources + excluded]
    assert len(ids) == len(set(ids)) and set(ids) == set(inventory)
    inputs = load("human_inputs") + load("animal_inputs")
    labels = {r["question_id"]: r["semantic_answer"] for r in load("supervision")}
    obs = {r["question_id"]: r for r in load("observations")}
    questions = {r["question_id"]: r for r in inputs}
    qids = [q for s in sources for q in s["question_ids"]]
    assert len(qids) == len(inputs) == len(set(qids))
    assert set(qids) == set(questions) == set(labels) == set(obs)
    splits, image_splits = defaultdict(set), defaultdict(set)
    stats = defaultdict(Counter)
    public, supervision, dispositions = [], [], []
    for s in sources:
        sid, split, category = s["source_id"], s["split"], s["category"]
        source = inventory[sid]
        assert source["image_sha256"] == s["image_sha256"] and split == source["split"]
        splits[s["source_group"]].add(split)
        image_splits[s["image_sha256"]].add(split)
        st = stats[split]
        st[category + "_sources"] += 1
        original, options = source["question"], source["options"]
        records = native[original_key(s["image"], original, options)] if original else []
        if original:
            assert len(records) == 1
        for qid in s["question_ids"]:
            q = questions[qid]
            assert (q["image_sha256"], q["split"], q["source_group"]) == (s["image_sha256"], split, s["source_group"])
            st[category + "_questions"] += 1
            st[category + "_tool_" + obs[qid]["status"]] += 1
            if obs[qid]["status"] == "unavailable":
                assert obs[qid]["image_sha256"] == s["image_sha256"] and obs[qid]["reason"]
        if category == "animal":
            assert len(s["question_ids"]) == 1 and original
            assert q["options"] == options and q["question"] == original
            assert labels[qid] in q["option_mapping"].values()
            st["animal_native_" + str(len(options))] += 1
            continue
        frames = {questions[k]["frame"]:k for k in s["question_ids"]}
        assert len(s["question_ids"]) == 2 and set(frames) == {"body","screen"}
        reason = "no_original_question"
        if original:
            st["human_original_present"] += 1
            reason = "paired_label_only"
            if s["annotation"]:
                path = Path(s["annotation"])
                assert sha256(path) == s["annotation_sha256"]
                ann = json.loads(path.read_text())
                label = ann["label"]
                assert ann["id"] == sid
                reason = "original_label_binding_mismatch"
                answer = label.get("semantic_answer")
                mapping = [norm_answer(opt) for opt in options]
                if (original == ann.get("question") == label.get("question") and
                    set(mapping) == {"left","right"} and len(mapping) == 2 and
                    answer == label.get("body_side") == labels[frames["body"]] and answer in mapping):
                    reason = "scorable"
                    key = sid + "_native"
                    public.append(dict(question_id=key, image=s["image"], question=original, options=options))
                    supervision.append(dict(question_id=key,semantic_answer=answer,
                                            option_index=mapping.index(answer),evidence_verified=False,
                                            annotation_sha256=s["annotation_sha256"]))
                    legacy = records[0]["answer"]
                    assert legacy in ("A","B")
                    st["native_legacy_disagreements"] += mapping[ord(legacy)-ord("A")] != answer
                    st["native_answer_" + answer] += 1
        st[reason] += 1
        dispositions.append(dict(source_id=sid, split=split, source_group=s["source_group"],
                                 status=reason, native_question_id=sid+"_native" if reason=="scorable" else None))
    assert all(len(v)==1 for v in [*splits.values(), *image_splits.values()])
    assert len(public) == len(supervision) == sum(s["scorable"] for s in stats.values())
    assert not output.exists()
    output.parent.mkdir(parents=True,exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=".inventory-",dir=output.parent))
    for name, rows in (("human_native_inputs",public),("human_native_supervision",supervision),
                       ("human_native_dispositions",dispositions)):
        jsonl(folder/(name+".jsonl"), rows)
    atom(folder/"manifest.json",dict(splits=stats, inventory_images=len(ids), published_images=len(sources),
        released_questions=len(questions), source_groups=len(splits), human_native_questions=len(public),
        release_sha256=sha256(RELEASE/"manifest.json"), inventory_sha256=sha256(INVENTORY),
        benchmark_sha256=sha256(BENCHMARK), bindings={f.name:sha256(f) for f in sorted(folder.glob("*.jsonl"))}))
    folder.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
