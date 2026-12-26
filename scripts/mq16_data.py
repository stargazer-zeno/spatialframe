"""Prepare a source- and prompt-grouped MirrorQA training diagnostic.

From the project root run python -B scripts/mq16_data.py NEW_PLAN. Uses
the approved native training manifest and content-verified local images.
Targets stay in the original manifest, never in the model-facing file.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

from mq8_data import DATA, IMAGES, digest, dump, read

SEED = 20261226
PART = re.compile(r"^which (hand|arm|foot|leg|ear|eye)\b",re.I)
SIDE = re.compile(r"\b(left|right)\b",re.I)


def key(k):
    return sha256((str(SEED)+":"+k).encode()).hexdigest()


def split(rows):
    """Never split an exact prompt, a repeated image or a common source."""
    owner = {}
    parent = list(range(len(rows)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i,(r,s) in enumerate(rows):
        for field in (("q",r["question"]),("s",s["source_group"]),("p",s["image_sha256"])):
            parent[find(i)] = find(owner.setdefault(field,i))
    clusters = {}
    for i in range(len(rows)):
        clusters.setdefault(find(i),[]).append(i)
    sizes = [0]*4
    ans = [None]*len(rows)
    for members in sorted(clusters.values(),key=lambda v:(-len(v),key(rows[v[0]][0]["id"]))):
        fold = sizes.index(min(sizes))
        for i in members:
            ans[i] = fold
        sizes[fold] += len(members)
    return ans


def prepare(plan):
    from PIL import Image
    m = json.loads((DATA/"manifest.json").read_bytes())["outputs"]
    for k in ("train_inputs.jsonl","sources.jsonl","train_gold.jsonl"):
        assert digest(DATA/k) == m[k]
    family = {r["id"]:r["family"] for r in read(DATA/"train_gold.jsonl")}
    src = {r["id"]:r for r in read(DATA/"sources.jsonl")}
    pairs = sorted(((r,src[r["id"]]) for r in read(DATA/"train_inputs.jsonl")
                    if family[r["id"]]=="human2" and PART.match(r["question"])
                    and not SIDE.search(r["question"])),key=lambda row:key(row[0]["id"]))
    assert len(pairs)==1072 and len({a["id"] for a,b in pairs})==1072
    with (IMAGES/"dedup_decisions.csv").open() as f:
        alias = {a["image"]:a["representative"] for a in csv.DictReader(f)}
    plan.mkdir()
    folds = split(pairs)
    with (plan/"public.jsonl").open("x") as pub,(plan/"index.jsonl").open("x") as idx:
        for i,(r,s) in enumerate(pairs):
            name = Path(r["image"]).name
            if not (IMAGES/"images"/name).is_file():
                name = alias[name]
            path = IMAGES/"images"/name
            assert name==Path(name).name and digest(path)==s["image_sha256"]
            with Image.open(path) as im:
                im.verify()
            opts = r["options"]
            assert [t[2:].strip() for t in opts]==["Left","Right"]
            print(json.dumps(dict(name=name,sha=s["image_sha256"],question=r["question"],
                                  options=opts)),file=pub)
            print(json.dumps(dict(id=r["id"],fold=folds[i],group=s["source_group"],
                                  part=PART.match(r["question"])[1].lower())),file=idx)
    dump(plan/"seal.json",dict(seed=SEED,n=len(pairs),code=digest(Path(__file__)),
        manifest=digest(DATA/"manifest.json"),files={k:digest(plan/k) for k in ("public.jsonl","index.jsonl")}))
    print("Verified",len(pairs),"folds",[folds.count(i) for i in range(4)],digest(plan/"public.jsonl"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    prepare(parser.parse_args().plan)
