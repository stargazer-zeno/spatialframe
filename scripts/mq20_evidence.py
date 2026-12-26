"""Audit historical hand/limb localization coverage on MQ16 training questions.

Usage: python -B scripts/mq20_evidence.py MQ16 MQ17 MQ10 NEW.json.
Exclude held-out sources, don't infer a target from the answer, and don't
change the original scores. Output aggregate provenance and omissions only.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from mq8_data import DATA, checked, digest, dump, read
from mq16_fit import require, load
from mq16_score import pairs

ANN = Path("data/annotations")
LIMBS = {"foot","hand","leg","arm"}


def whitelist(path, names, pair=False):
    """Open record bodies only for known training IDs, with body rows where needed."""
    key = "pair_id" if pair else "sample_id"
    pat = re.compile(r'"' + key + r'"\s*:\s*"(mq_[a-f0-9]{20})"')
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            hit = pat.search(line)
            if hit is None or hit[1] not in names:
                continue
            if pair and (not re.search(r'"split"\s*:\s*"train"',line)
                         or not re.search(r'"frame"\s*:\s*"body"',line)):
                continue
            r = json.loads(line)
            if r.get("split","train") != "train" or r.get("pilot_split","train") != "train":
                continue
            if pair and (r["frame"] != "body" or r["split"] != "train"):
                continue
            require(r[key] == hit[1] and r[key] not in result, "ambiguous historical key")
            result[r[key]] = r
    return result


def confirmed(r, pair):
    """An assisted confirmation is still distinct from independent adjudication."""
    c = (r.get("human_review") or {}).get("confirmed_fields")
    if not c or not c.get("answerable") or not c.get("pair_verified"):
        return False
    side = r.get("body_identity" if pair else "identity")
    box = r.get("target_box")
    if not (side in ("left","right") and side == c.get("identity")
            and box and box == c.get("target_box") and len(box)==4
            and box[2] > box[0] and box[3] > box[1]):
        return False
    return pair or (r.get("status") == "human_reviewed"
                    and all(k in r and r[k]==v for k,v in c.items()))


def inventory(by_id, rows, pilot):
    selection = (Path("data/pilot_v1") if pilot else ANN/"expansion_v1")/"selection.jsonl"
    chosen = whitelist(selection, by_id)
    for key,r in chosen.items():
        require(r["split"]==r["pilot_split"]=="train" and key=="mq_"+r["sha256"][:20]
                and r["sha256"]==rows[by_id[key]]["sha"], "source mismatch")
    if pilot:
        # The packet supplies the wording only. A pending row cannot certify geometry.
        wording = whitelist(ANN/"assisted_pilot_v1/review_packet.jsonl",chosen)
        review = whitelist(ANN/"assisted_reviewed_v2/pairs.jsonl",chosen,True)
    else:
        review = wording = whitelist(ANN/"assisted_reviewed_v3/accepted_reviews.jsonl",chosen)
    accepted = {}
    for key,r in review.items():
        i = by_id[key]
        if key not in wording or wording[key]["question"] != rows[i]["question"]:
            continue
        if confirmed(r,pilot):
            require(r["evidence_verified"] is False, "review status changed")
            accepted[i] = (r["target_box"],r["body_identity" if pilot else "identity"])
    return accepted


def matched(ix, mask):
    c = mask[ix].sum(1)
    return dict(both=int((c==2).sum()),one=int((c==1).sum()),none=int((c==0).sum()))


def inside(points, box):
    x,y,u,v = box
    return sum(x <= i <= u and y <= j <= v for i,j in points)


def audit(a,d,o):
    seal = load(DATA/"manifest.json")["outputs"]
    for file in ("train_gold.jsonl","train_inputs.jsonl","sources.jsonl","annotations.jsonl"):
        require(digest(DATA/file)==seal[file], "training manifest drift")
    inputs, targets, sources, anns = [{r["id"]:r for r in read(DATA/name)} for name in
                      ("train_inputs.jsonl","train_gold.jsonl","sources.jsonl","annotations.jsonl")]
    require(inputs.keys()==targets.keys()==sources.keys()==anns.keys() and len(anns)==2247,
            "training inventory")
    rows = checked(a/'plan','public.jsonl','seal.json')
    idx = checked(a/'plan','index.jsonl','seal.json')
    require(len(rows)==len(idx)==1072, "MQ16 size")
    part = np.array([r['part'] for r in idx])
    y = np.array([1 if targets[j["id"]]["answer"]=="B" else -1 for j in idx])
    for r,j in zip(rows,idx):
        i = j["id"]
        require(inputs[i]["question"]==r["question"] and inputs[i]["options"]==r["options"]
                and targets[i]['answer'] in ('A','B') and r['sha']==sources[i]['image_sha256']
                and anns[i]['training_eligible'], 'unaligned question')
    by_id = {"mq_"+r['sha'][:20]:i for i,r in enumerate(rows) if part[i] in LIMBS}
    require(len(by_id)==728,"limb selection or ID collision")
    extra = inventory(by_id,rows,False)
    pilot = inventory(by_id,rows,True)
    require(not set(pilot)&set(extra),"duplicated items")
    union = {**extra, **pilot}
    exported = whitelist(ANN/"assisted_reviewed_v3/pairs.jsonl",by_id,True)
    valid = set()
    for k,r in exported.items():
        i = by_id[k]
        if confirmed(r,True) and i in union:
            require(union[i] == (r["target_box"],r["body_identity"]), "inconsistent review")
            valid.add(i)
    report = ANN/"assisted_reviewed_v3/all_new_pairs.jsonl.report.json"
    skipped = {by_id[r["sample_id"]]:r["reason"] for r in load(report)["skipped"]
               if r["sample_id"] in by_id}
    omitted = set(union)-valid
    require(omitted <= skipped.keys(), "unexplained omission")
    old = checked(o/'sample','labels.jsonl','seal.json')
    old_images = {r['pair'] for r in old if r['source']=='mirror'}
    old_ids = {i for i,r in enumerate(rows) if r["sha"] in old_images}
    require(len(old_ids)==10 and old_ids <= valid,"MQ10 alignment")
    candidates = {r['sha']:r['points'] for r in checked(d/'plan','items.jsonl','seal.json')
                  if r["group"]=="mirror"}
    ix = pairs(rows,y)
    paired = ix[np.isin(part[ix[:,0]],list(LIMBS))]
    hands = paired[part[paired[:,0]]=="hand"]

    def summarize(group):
        mask = np.isin(np.arange(len(rows)), list(group))
        points = {i:inside(candidates[rows[i]['sha']],union[i][0]) for i in group
                  if rows[i]['sha'] in candidates}
        disagreement = [i for i in group if (union[i][1]=="right") != (y[i]>0)]
        return dict(n=len(group), by_part=dict(Counter(part[mask])),
                    conflicts=dict(Counter(part[disagreement])),
                    limbs=matched(paired,mask), hands=matched(hands,mask),
                    candidate_overlap=dict(Counter(str(n) for n in points.values())),
                    unique_hand_pairs=matched(hands,np.isin(np.arange(len(rows)),
                                              [i for i,n in points.items() if n==1])))
    return dict(code=digest(Path(__file__)), inventory=len(anns),
                verified=sum(bool(r['evidence_verified']) for r in anns.values()),
                native_review=sum(r.get('human_review') is not None for r in anns.values()),
                limb_pairs=len(paired),hand_pairs=len(hands),
                expansion=summarize(extra),pilot=summarize(pilot),all_assisted=summarize(union),
                exported=summarize(valid),not_exported=summarize(omitted),
                old=summarize(old_ids),additional=summarize(set(union)-old_ids),
                reasons=dict(Counter(skipped[i] for i in omitted)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("a","d","o","out"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    result = audit(args.a,args.d,args.o)
    dump(args.out,result)
    print(args.out,result["all_assisted"],result["additional"])
