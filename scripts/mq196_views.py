"""Fixed menus and semantic choices for MQ196.

Used by input export, blind capture and voting. Codes are 0 for body, 1 for
camera, 2 for motion, 3 for insufficient context and -1 for tied scores.
"""
from pathlib import Path
import re
import numpy as np
from mq180_data import require, digest
from mq193_fit import sources

PIN = "651ba09747d9f5ff61663f8433e8bf299926f692649e19b7a3059da1703ea7fd"
PLAN = Path(__file__).resolve().parents[1]/"reports/mq196_route/protocol.md"
SEED = 20270102
REPS = 10000
MENU = ("the person's own forward axis, defined by the orientation of their torso",
        "distance along the camera axis, measured toward or away from the viewer",
        "direction of travel or the direction in which equipment points",
        "the wording gives insufficient information to distinguish these frames")
HEADER = ("Identify the reference frame intended by the spatial comparison in the question. "
          "The image is unavailable. Base your choice on the wording alone. "
          "Select the best interpretation among the listed alternatives. "
          "Return only its uppercase letter.\n")
OPTIONS = re.compile(r"(?i)\b(?:options?|answer|response|output|reply|respond|choose only)\b|(?:^|\s)[(]?[AB][).:]\s+")
SIDE = re.compile(r"(?i)\b(?:left|right)(?:most|ward|wards|handed)?\b")


def code():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN]+sources("196_views")


def clean(text):
    require(isinstance(text,str) and "<|" not in text and "|>" not in text,"text")
    question = text.split("?",1)[0].strip()
    question = re.split(r"(?i)\s+(?:options?|answer|output|reply|respond)\s*:",question,1)[0]
    s = " ".join(SIDE.sub("[side]",question).split())+"?"
    require(re.match(r"^Which (foot|leg)\b",s,re.I) and len(s)<512 and
            not OPTIONS.search(s) and not SIDE.search(s),"uncontrolled prompt")
    return s


def prompts(text,n):
    require(n in (2,4) and clean(text)==text,"prompt")
    menu = MENU[:n]
    def format_order(items):
        return (HEADER+"\n".join("ABCD"[i]+". "+item for i,item in enumerate(items))+
                "\nQuestion: "+text)
    return [format_order(menu),format_order(menu[::-1])]


def decoded(two,four):
    require(two.ndim==3 and two.shape[1:]==(2,2) and four.shape==(len(two),2,4) and
            np.isfinite(two).all() and np.isfinite(four).all(),"logits")
    def semantic(a):
        z = np.stack([a[:,0],a[:,1,::-1]],axis=1).astype(float)
        chosen = np.argmax(z,axis=2)
        chosen[(z==z.max(2,keepdims=True)).sum(2)!=1] = -1
        return z,chosen
    z,order = semantic(two)
    margin = z[:,:,1]-z[:,:,0]
    _,choices = semantic(four)
    q = (margin.mean(1)>0).astype(int)
    ok = (choices[:,0]==choices[:,1])&np.isin(choices[:,0],[0,1])
    picked = np.where(ok,choices[:,0],-1)
    return q,picked,margin,order,choices


def permute(route,category,part):
    """Generate assignments without labels, preserving all fallback positions."""
    n = len(route)
    require(route.shape==category.shape==part.shape==(n,) and
            np.isin(route,[-1,0,1]).all(),"assignment")
    rng = np.random.default_rng(SEED)
    out = np.tile(route.astype(np.int8),(REPS,1))
    for key in sorted(set(zip(category,part,strict=True))):
        rows = np.flatnonzero((category==key[0])&(part==key[1])&(route>=0))
        if len(rows)>1:
            out[:,rows] = rng.permuted(out[:,rows],axis=1)
    return out
