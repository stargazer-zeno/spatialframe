"""Build a 22-feature residual answerer from frozen native option scores and public foot matches.

Used by the independent joint evidence runner. No label or private teacher feature is consumed.
First-stage observations and per-option score axes must match the original image and question.
"""
import math
from pathlib import Path
import re

import numpy as np

import native_semantic_evidence as evidence
from mirrorframe import native_gain_gate as gate
from mirrorframe.pipeline_full import digest as public_digest
from native_chain_scores import check, load, sha

TRAIN_SHA="671588163f8a9e1fadc290f723aa0638a390316249c64ad18485d4d9c6b53012"
NEW_NAMES=("paw_side_match","paw_front_hind_match","paw_exact_match",
           "original_winner_share","original_probability_std","observed_winner_share","observed_probability_std")
FEATURE_NAMES=tuple(evidence.FEATURE_NAMES)+NEW_NAMES
PAWS={"left_front","right_front","left_hind","right_hind"}
TRAIN_FIELDS={"id","stage","source_group","image_sha256","question_sha256","target_box","target_status","pose_status",
              "paw_centers","unique_match_option","matched_anatomy","pose_receipt_sha256","target_record_hashes","evidence_verified"}


def anatomical_option(text):
    terms=re.sub(r"^[A-D][.)]\s*","",text,flags=re.I).lower().split()
    side=[x for x in terms if x in ("left","right")]
    limb=[("front" if x in ("front","fore") else "hind") for x in terms if x in ("front","fore","hind","rear","back","posterior")]
    return side[0]+"_"+limb[0] if len(side)==len(limb)==1 else None


def eligible(item):
    return item["category"]=="animal" and len(item["options"])==4 and {anatomical_option(x) for x in item["options"]}==PAWS


def evidence_map(path, items, split, expected_hash):
    check(sha(path)==expected_hash,"Public geometry changed")
    public=load(path)
    required=TRAIN_FIELDS if split=="train" else TRAIN_FIELDS|{"target_request","pose_request"}
    by_id={r["id"]:r for r in public}
    want={r["id"] for r in items if r["category"]=="animal" and len(r["options"])==4} if split=="train" else {r["id"] for r in items}
    check(len(public)==len(by_id) and set(by_id)==want,"Evidence/manifest ID mismatch")
    shared={r["id"]:r for r in items}
    for r in public:
        item=shared[r["id"]]
        check(required.issubset(r) and r["evidence_verified"] is False,"Missing machine evidence provenance")
        check(r["source_group"]==item["source_group"] and r["image_sha256"]==item["image_sha256"]
              and r["question_sha256"]==public_digest(item["question"]),"Geometry belongs to another question")
        # Only the allow-listed fields below are used. Unknowns, hidden targets and failed localization yield no match.
        permitted=eligible(item)
        box=r["target_box"]
        points=r["paw_centers"]
        check(isinstance(points,dict) and set(points).issubset(PAWS),"Invalid deployable points")
        if box is not None:
            check(len(box)==4 and all(math.isfinite(x) for x in box) and 0<=box[0]<box[2]<=1000 and 0<=box[1]<box[3]<=1000,"Invalid visible frame")
        for point in points.values():
            check(len(point)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<=1000 for v in point),"Invalid visible point")
        hits=[] if box is None or not permitted else [name for name,(x,y) in points.items() if box[0]<=x<=box[2] and box[1]<=y<=box[3]]
        name=hits[0] if len(hits)==1 else None
        index=[anatomical_option(x) for x in item["options"]].index(name) if name is not None else None
        check(name==r["matched_anatomy"] and index==r["unique_match_option"],"Cannot reconstruct exact target-paw match")
        if split=="dev":
            check(r["target_request"]==permitted and r["pose_request"]==(permitted and box is not None),
                  "Public target and blind-pose requests disagree with preregistered rule")
    return {k:{f:r[f] for f in required} for k,r in by_id.items()}


def order_features(rotations,field):
    n=len(rotations)
    check(n in (2,4),"Incomplete order series")
    matrix=[]
    original=list(range(n))
    for shift,r in enumerate(rotations):
        expected=[(j+shift)%n for j in original]
        check(r["shift"]==shift and r["original_slot"]==expected,"Cyclic axis mismatch")
        z=np.asarray(r[field],dtype=float)
        check(z.shape==(n,) and np.isfinite(z).all(),"Invalid physical probabilities")
        p=np.exp(z-z.max());p/=p.sum()
        aligned=np.empty(n);aligned[expected]=p
        matrix.append(aligned)
    matrix=np.array(matrix)
    winners=(matrix.max(1,keepdims=True)-matrix)<=gate.TIE_ATOL
    votes=(winners/winners.sum(1,keepdims=True)).mean(0)
    return np.column_stack([votes,matrix.std(axis=0,ddof=0)])


def enhance(item,old,rotations,public):
    n=len(item["options"])
    check(item["id"]==old["id"] and old["n"]==n,"Wrong source parent")
    logits=np.asarray(old["base_logits"],dtype=float).copy()
    original=np.asarray(old["features"],dtype=float)
    check(original.shape==(n,15) and evidence.choose(logits,item["options"])==old["agent"],"Inconsistent old parent")
    first=eligible(item)
    check(public is not None or not first,"Missing applicable foot record")
    match=public["unique_match_option"] if public else None
    second=first and public["target_box"] is not None
    request=bool(old["request"] or first)
    usable=request and item["observation"] is not None
    check(not old["available"] or usable,"Lost old observation")
    identity=np.zeros((n,3))
    if match is not None:
        check(first and second and 0<=match<n,"Match without real requests")
        _,sides,limbs=evidence.semantic_axes(item["options"])
        identity[:,0]=sides==sides[match]
        identity[:,1]=limbs==limbs[match]
        identity[match,2]=1
        logits[match]+=1.+float(np.ptp(logits))
    strong=evidence.choose(logits,item["options"])
    check(strong==(match if match is not None else old["agent"]),"Enhanced parent failed to adopt match or preserve fallback")
    raw=order_features(rotations,"direct")
    marked=order_features(rotations,"marked") if usable else np.zeros((n,2))
    features=np.column_stack([original,identity,raw,marked])
    check(features.shape==(n,22) and np.isfinite(features).all(),"Unexpected joint features")
    return dict(old,id=item["id"],old_agent=old["agent"],old_request=old["request"],old_available=old["available"],
                agent=strong,request=request,available=usable,target_request=first,extra_target_request=first and not old["request"],
                pose_request=bool(second),matched=(match is not None),match=match,base_logits=logits.tolist(),features=features.tolist())
