"""Post-hoc arm-only control on the frozen MQ107 proposals.

python -B scripts/mq107_control.py read RUN SUPPORT_PIN MQ106 NEW
python -B scripts/mq107_control.py score RUN SUPPORT_PIN MQ106 BLIND PIN MQ88 MQ105 NEW_JSON
One arm detector call per photo, no use of detected hands for the arm-only predictions.
"""
import argparse
import json
from pathlib import Path

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_geometry import dilation
from mq89_stats import compare
from mq106_capture import unpack
from mq106_inputs import REGISTRY, PAIR, SEED
from mq107_detect import INPUT
from mq107_read import select, read, RAW
from mq107_score import match, convert
from mq107_arm import PROTOCOL


def build(run, support, prior, dest):
    import cv2
    cv2.setNumThreads(1)
    info = load(run/"support/seal.json", support)
    require(info["plan"] == digest(PROTOCOL), "supplement")
    root = run/"arm_raw"
    seal(root, info["arm"])
    table = [json.loads(line) for line in (root/"raw.jsonl").read_text().splitlines()]
    images = load(prior/"visor/prompts.json",
                  load(prior/"visor/seal.json", INPUT)["files"]["prompts.json"])
    raw = prior/"visor_raw"
    seal(raw, RAW)
    masks = unpack(raw/"masks.bin", load(raw/"records.json"))
    decisions = []
    kernel = dilation()
    for p, r, m in zip(images, table, masks, strict=True):
        require(p["sha"] == r["sha"], "photo")
        arms, status = select(r["boxes"])
        decisions.append(dict(sha=p["sha"], hands=arms, status=status,
                              votes=read(p["box"], arms, m, kernel)["votes"]))
    require(len(decisions) == 764, "population")
    dest.mkdir()
    dump(dest/"votes.json", decisions)
    dump(dest/"seal.json", dict(support=support, code=digest(Path(__file__)),
             files={"votes.json": digest(dest/"votes.json")}))
    print("arm-only", len(decisions), digest(dest/"seal.json"))


def score(run, support, prior, dest, pin, previous, groups, out):
    info = seal(dest, pin)
    require(info["support"] == support and info["code"] == digest(Path(__file__)), "frozen control")
    seal(run/"support", support)
    seal(prior/"visor", INPUT)
    refs = load(prior/"visor/join.json")
    photos = load(prior/"visor/prompts.json")
    paired = load(run/"support/votes.json")
    control = load(dest/"votes.json")
    rows = load(previous/"data/rows.json", REGISTRY)
    pairs = [tuple(map(tuple, g)) for g in load(groups/"contact/pairs.json", PAIR)]
    votes = {}
    cover = set()
    for p, ref, full, raw in zip(photos, refs, paired, control, strict=True):
        require(p["sha"] == full["sha"] == raw["sha"], "photo")
        q = (ref["i"], ref["j"])
        slots, _ = match(raw["hands"], ref["hands"])
        combined, _ = match(full["panels"]["A"]["hands"], ref["hands"])
        bare = convert(raw["votes"], slots)
        local = convert(full["panels"]["H"]["votes"], combined)
        same = convert(full["panels"]["A"]["votes"], combined)
        votes[q] = dict(bare, local_S=local["S"], local_V=local["V"], same_S=same["S"], same_V=same["V"])
        if raw["hands"]:
            cover.add(q)
    queries = [(q,) for g in pairs for q in g]
    require(len(cover) <= len(votes) == 764 and len(queries) == 794, "denominator")
    template = dict.fromkeys(next(iter(votes.values())), 0)
    for q, in queries:
        votes.setdefault(q, template)
    contrasts = [(tag+"_"+s, s) for s in "SV" for tag in ("local", "same")]
    exact = compare(rows, votes, pairs, contrasts, boot=True)
    singles = compare(rows, votes, queries, ())
    old = load(run/"support.json")
    require(old["seal"] == support and all(exact["hits"][tag+"_"+s] ==
            old["panels"]["selected"]["A_"+tag]["hits"][s]
            for tag in ("local", "same") for s in "SV"), "combined totals")
    result = dict(seal=pin, seed=SEED, support=support, valid=len(cover), pairs=exact,
                  single=singles, covered_pairs=sum(all(q in cover for q in g) for g in pairs))
    dump(out, result)
    print(out.resolve(), result["valid"], result["covered_pairs"], exact["hits"], singles["hits"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("read", "score"))
    ap.add_argument("root", type=Path)
    ap.add_argument("support")
    ap.add_argument("prior", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("rest", nargs="*")
    a = ap.parse_args()
    if a.stage == "read":
        build(a.root, a.support, a.prior, a.dest)
    else:
        score(a.root, a.support, a.prior, a.dest, a.rest[0], *map(Path, a.rest[1:]))
