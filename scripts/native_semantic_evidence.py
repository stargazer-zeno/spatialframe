"""Inference for a shared per-option answerer with optional audited anatomical pose evidence.

Call will_request(item, v1_requested), then decide(item, raw_probs, v1_requested,
v1_accepted, fetch). The item is the frozen PUBLIC scorer row. fetch is lazy, takes
no arguments and returns (outer tool result JSON bytes/dict, marked probabilities
or View or None). No inference feature uses IDs, paths, gold, letter positions,
teacher text, backend IDs, or tool rationale. All output indices are on the supplied
public options axis; zeroing the pose contribution gives geo_zero_idx == v1_idx.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image
from mirrorframe.pipeline_full import digest as api_digest
from mirrorframe.tool_recovery_v5 import JOINTS, SELECT_PROMPT
from native_human_pose_policy import pose_features


FEATURE_NAMES = (
    "raw_logp", "marked_logp", "marked_minus_raw_logp",
    "raw_side_logmass", "marked_side_logmass", "marked_minus_raw_side_logmass",
    "raw_forehind_logmass", "marked_forehind_logmass", "marked_minus_raw_forehind_logmass",
    "signed_pose_side_match", "signed_pose_confidence", "option_left_vs_right",
    "option_front_vs_hind", "marked_probabilities_present", "pose_side_present",
)
VISUAL_FEATURE_INDICES = (1, 2, 4, 5, 7, 8, 9, 10, 13, 14)
POSE_FEATURE_INDICES = (9, 10, 14)
TIE_ATOL = 1e-12  # On normalized action probabilities, same as the frozen v1 view.
TINY = np.finfo(float).tiny
STRIP_LABEL = re.compile(r"^\s*[a-d]\s*[.):]\s*", re.I)


@dataclass
class Decision:
    source: str
    side: str | None
    strength: float
    request: bool
    available: bool
    v1_accepted: bool
    parent_idx: int
    v1_idx: int
    geo_zero_idx: int
    base_logits: np.ndarray
    features: np.ndarray


def require(ok, why):
    if not ok:
        raise ValueError(why)


def text_body(option):
    return " ".join(STRIP_LABEL.sub("", option.strip()).casefold().split())


def semantic_axes(options):
    require(len(options) in (2,4), "Expected two or four native options")
    names = tuple(text_body(x) for x in options)
    require(len(set(names)) == len(names) and all(names), "Option text cannot uniquely break a tie")
    sides, depths = [], []
    for name in names:
        words = set(re.findall(r"[a-z]+",name))
        l, r = "left" in words, "right" in words
        front = bool(words & {"front","fore","foreleg","forelimb","forepaw"})
        hind = bool(words & {"hind","rear","back","posterior","hindleg","hindlimb","hindpaw"})
        sides.append(0 if l==r else (1 if l else -1))
        depths.append(0 if front==hind else (1 if front else -1))
    return names, np.asarray(sides), np.asarray(depths)


def compatible(item):
    _, sides, _ = semantic_axes(item["options"])
    return item["route"] == "limb_v3" and item["part"] in JOINTS and set(sides) == {-1,1}


def will_request(item, v1_requested):
    """Pre-call: only route/part and option strings are inspected."""
    return bool(v1_requested) or compatible(item)


def probabilities(view, n):
    p = np.asarray(getattr(view, "probs", view), dtype=np.float64)
    require(p.shape==(n,) and np.isfinite(p).all() and (p>=0).all(), "Invalid option probabilities")
    mass = math.fsum(p)
    require(abs(mass-1.)<=1e-6, "Unnormalized option probabilities")
    return p / mass


def choose(logits, options):
    """Return an original-axis index; break probability ties by unlettered semantic text."""
    z=np.asarray(logits,dtype=np.float64)
    require(z.shape==(len(options),) and np.isfinite(z).all(),"Invalid parent logits")
    p=np.exp(z-np.max(z))
    p/=math.fsum(p)
    names,_,_=semantic_axes(options)
    ids=np.flatnonzero(np.max(p)-p<=TIE_ATOL)
    return min((int(i) for i in ids),key=lambda i:names[i])


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def transport_digest(root, source, source_hash):
    """Verify the exact bytes given to the API. Never create transport files."""
    source=Path(source)
    require(file_hash(source)==source_hash, "Changed original or candidate sheet")
    with Image.open(source) as im:
        unchanged=max(im.size)<=1600 and source.stat().st_size<=3*1024*1024 and im.getexif().get(274,1)==1
    if unchanged:
        return source_hash
    image=root/"transport_images"/(source_hash+"_1600_3145728.jpg")
    meta=read(image.with_suffix(".json"))
    actual=file_hash(image)
    require(meta["transport_sha256"]==actual and meta["source_sha256"]==source_hash,"Changed API transport image")
    return actual


def observation(item, supplied=None):
    record_path=Path(item["tool_record"])
    raw=supplied if isinstance(supplied,bytes) else record_path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==item["tool_record_sha256"],"Changed observation source record")
    record=json.loads(raw)
    if supplied is not None and not isinstance(supplied,bytes):
        require(record==supplied,"Supplied record disagrees with frozen bytes")
    require(record["id"]==item["id"],"Observation id mismatch")
    ob=record["observation"]
    require(ob["status"] in {"ok","unavailable"}, "Missing tool disposition")
    if ob.get("input_identity") is not None:
        ident=ob["input_identity"]
        require(ident["question_id"]==item["id"] and ident["image_sha256"]==item["image_sha256"]
                and ident["question"]==item["question"],"Different tool input")
    if ob["status"]=="unavailable":
        return ob,None
    require(ob.get("evidence_verified") is False,"Unverified machine provenance expected")
    require(ob["image"]==item["observation"] and ob["proposed_image_sha256"]==item["marked_sha256"]
            and file_hash(ob["image"])==item["marked_sha256"],"Different marked view")
    return ob,record_path.parent.parent


def anatomical_evidence(item, ob, root):
    """Verify candidate ownership and API selection, then apply the fixed physical rule."""
    require(ob.get("input_identity") is not None and ob["geometry_origin"]=="actual_dino_rtmw","Unexpected limb tool")
    tool=ob["tool"]
    require(tool["is_gold"] is False and tool["status"]=="ok" and tool["evidence_verified"] is False,"Invalid pose evidence")
    k=item["id"]
    require(isinstance(k,str) and re.fullmatch(r"[a-zA-Z0-9_-]+",k) is not None,"Unsafe item identity")
    cp=read(root/"human_candidates"/(k+".json"))
    require(cp["status"]=="complete" and cp["image_sha256"]==item["image_sha256"]
            and cp["public_question"]==item["question"],"Candidate packet input changed")
    candidates=cp["record"]
    require(candidates["actual_tool"] is True and candidates["is_gold"] is False
            and candidates["kind"]==item["part"],"Wrong candidate pack provenance")
    cfg=read(root/"protocol.json")
    require(cfg["model"]=="gemini-3.8-flash" and cfg["base_url"]=="https://api.mixrouter.com/v1","Frozen selector changed")
    binding=api_digest(dict(text=item["question"], prompt=SELECT_PROMPT,model=cfg["model"],
                            base_url=cfg["base_url"],images=[
                                transport_digest(root,item["image"],item["image_sha256"]),
                                transport_digest(root,cp["sheet"],cp["sheet_sha256"])]))
    selection=read(root/"items"/k/"candidate_select.json")
    require(selection["status"]=="ok" and selection["binding"]==binding,"Different selector request/response")
    cid=selection["value"]["candidate_id"]
    matches=[c for c in candidates["candidates"] if c["id"]==cid]
    require(len(matches)==1 and matches[0]==tool["selected_candidate"],"Selected candidate mismatch")
    candidate=matches[0]
    idx=candidate["owner_index"]
    require(type(idx) is int and 0<=idx<len(candidates["owners"]),"Invalid candidate owner")
    owner=candidates["owners"][idx]
    require(owner==tool["selected_owner"] and owner["raw_pose"]==tool["raw_pose"]
            and candidate["box"]==tool["observations"]["target_box"],"Different owner, joints, or target")
    source=candidate["origin"]
    if source=="rtmw_joint_envelope":
        joints=set(candidate.get("joints",[]))
        sides=[i for i,group in enumerate(JOINTS[item["part"]]) if joints and joints.issubset(group)]
        if len(sides)==1:
            return source,("left","right")[sides[0]],1.
    if source=="dino_part":
        margin=float(pose_features(tool,item["part"])[0])
        require(math.isfinite(margin),"Nonfinite anatomical distance")
        if margin:
            return source,("left" if margin>0 else "right"),abs(margin)
    return "no_supported_side",None,0.


def marginal_logmass(p, axes):
    result=np.zeros(len(p),dtype=np.float64)
    for value in (-1,1):
        selected=axes==value
        if np.any(selected):
            result[selected]=math.log(max(TINY,math.fsum(p[selected])))
    return result


def features(raw, marked, sides, depths, side, strength):
    n=len(raw)
    zeros=np.zeros(n)
    has_marked=marked is not None
    rawlog=np.log(np.maximum(raw,TINY))
    marklog=np.log(np.maximum(marked,TINY)) if has_marked else zeros
    rs,rd=marginal_logmass(raw,sides),marginal_logmass(raw,depths)
    ms=marginal_logmass(marked,sides) if has_marked else zeros
    md=marginal_logmass(marked,depths) if has_marked else zeros
    match=sides*(1 if side=="left" else -1 if side=="right" else 0)
    return np.column_stack((rawlog,marklog,marklog-rawlog if has_marked else zeros,
                            rs,ms,ms-rs if has_marked else zeros,
                            rd,md,md-rd if has_marked else zeros,
                            match,match*strength,sides,depths,np.full(n,has_marked),np.full(n,side is not None)))


def decide(item, raw_probs, v1_requested, v1_accepted=False, fetch=None):
    """Build the fixed parent and per-option features. No I/O occurs on a direct decision.

    fetch() must return (record, marked_view_or_None); a zero-argument marked-view
    loader may be passed in the second slot to defer readout until availability passes.
    If omitted, read only the actual
    observation for geometry. v1_accepted can be a precomputed bool or a callable on the
    fetched marked view. Asking to retain a v1 marked answer requires its real readout.
    """
    options=item["options"]
    _,sides,depths=semantic_axes(options)
    raw=probabilities(raw_probs,len(options))
    asked=will_request(item,v1_requested)
    available=accepted=False
    side=None
    strength=0.
    source="not_requested"
    marked=None
    if asked:
        supplied,view=fetch() if fetch is not None else (None,None)
        ob,root=observation(item,supplied)
        available=ob["status"]=="ok"
        source="no_supported_side" if available else "tool_unavailable"
        if available:
            if callable(view):
                view=view()
            if view is not None:
                marked=probabilities(view,len(options))
            if v1_requested:
                if callable(v1_accepted):
                    require(view is not None, "A v1 post-call decision needs the real marked probabilities")
                    accepted=bool(v1_accepted(view))
                else:
                    accepted=bool(v1_accepted)
                require(not accepted or marked is not None,"Missing v1 accepted readout")
            if compatible(item):
                source,side,strength=anatomical_evidence(item,ob,root)
    direct_logits=np.log(np.maximum(raw,TINY))
    preserved=np.log(np.maximum(marked,TINY)) if accepted else direct_logits
    v1_idx=choose(preserved,options)
    if side is not None:
        base_logits=direct_logits.copy()
        matching=(sides==(1 if side=="left" else -1))
        base_logits[matching]+=1.+float(np.ptp(direct_logits))
    else:
        base_logits=preserved.copy()
    design=features(raw,marked,sides,depths,side,strength)
    return Decision(source,side,strength,asked,available,accepted,choose(base_logits,options),v1_idx,v1_idx,base_logits,design)
