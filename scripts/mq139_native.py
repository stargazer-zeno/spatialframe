"""MirrorQA original-question interface for MQ138, used by mq139_contract and model runners.

Call prepare once with the original question, original options and per-image tool
callbacks. requests emits model work for one shift. finish accepts one native
letter or two margins already aligned as in mq122_policy.predict.
"""
from string import ascii_uppercase
import numpy as np

from annotation.native_official import rotated
from mq16_data import PART, SIDE
from mq32_subject import route
from mq77_policy import require, sign
import mq138_policy as policy

ARMS = ("D1","D2","L","X","M","Full","Max")
PARTS = ("hand","foot","leg")


class ObservationUnavailable(Exception):
    """A per-image tool failure. Callers must keep the actual tool ledger."""


def validate(options):
    require(isinstance(options,(list,tuple)) and len(options) in (2,4) and
            all(isinstance(v,str) and v.startswith(ascii_uppercase[i]+".") and v[2:].strip()
                for i,v in enumerate(options)), "malformed original options")


def scope(question, options):
    """Return the body part or a fallback reason. No family or other metadata."""
    validate(options)
    require(isinstance(question,str) and question.strip(), "empty question")
    if len(options) != 2:
        return None, "four"
    if [x[2:].strip() for x in options] != ["Left","Right"]:
        return None, "choices"
    match = PART.match(question)
    if not match or match[1].lower() not in PARTS:
        return None, "other"
    if SIDE.search(question):
        return None, "side"
    part = match[1].lower()
    if question.lower().split()[1] != part:
        return None, "syntax"
    if part != "hand":
        try:
            route(question)
        except ValueError:
            # The frozen subject detector requires a single question.
            return None, "syntax"
    return part, "eligible"


def observe(frame, depth, detect, crop):
    """Bind one image. Tools manage loading, execution, billing and failure logs."""
    def run(q, part, arm):
        size, points = frame()
        return policy.dispatch(q,part,size,points,depth,detect,crop,arm)
    return run


def prepare(question, options, arm, run):
    require(arm in ARMS, "unknown arm")
    part, why = scope(question,options)
    item = dict(question=question, options=tuple(options), arm=arm, part=part, reason=why)
    if arm == "D1" or not part:
        return dict(item, kind="native")
    if arm == "D2":
        return dict(item, kind="direct", order=1)
    try:
        decision = run(question,part,arm)
    except ObservationUnavailable:
        return dict(item, kind="native", reason="unavailable")
    require(set(decision) == {"kind","use","order","vote","xy"}, "decision fields")
    k, vote, order = decision["kind"], decision["vote"], decision["order"]
    require(order in (-1,1) and (k in policy.PAID and vote == 0 or
            k in ("single","geometry","depth",*policy.NEW) and order == 1 and vote in (-1,1)), "vote")
    if k in ("original","restored"):
        xy = np.array(decision["xy"],float)
        require(xy.shape == (2,2) and np.isfinite(xy).all() and xy[0,0] < xy[1,0], "markers")
    else:
        require(order == 1 and not decision["xy"], "unexpected mapping")
    return dict(item, **decision)


def options_at(item, shift):
    opts = item["options"]
    require(type(shift) is int and 0 <= shift < len(opts), "external shift")
    return rotated(opts,shift)


def requests(item, shift, model):
    """Return visible query specifications. A marked margin is screen-right minus left."""
    opts = options_at(item,shift)
    require(model in ("q4","q8","iv"), "model")
    q, k = item["question"], item["kind"]
    if k == "native":
        return [dict(question=q, options=opts)]
    if k == "direct":
        return [dict(question=q, options=rotated(opts,j)) for j in (0,1)]
    if k in ("original","restored"):
        base = dict(question=q, xy=item["xy"])
        if model == "iv" and item["arm"] != "L":
            base["order"] = item["order"]
        return [dict(base, swap=bool(j)) for j in (0,1)]
    return []


def as_letter(options, shift, vote):
    require(vote in (-1,0,1) and len(options) == 2 and type(shift) is int and shift in (0,1),
            "binary vote")
    if not vote:
        return ""
    return "AB"[(int(vote > 0)-shift)%2]


def align(item, shift, margins):
    """Convert the two raw B-minus-A or second-color-minus-first margins for finish."""
    options_at(item,shift)
    require(item["kind"] in policy.PAID, "not a dual query")
    z = np.asarray(margins,float)
    require(z.shape == (2,) and np.isfinite(z).all(), "raw margins")
    factor = -1 if item["kind"] == "direct" and shift else 1
    return z*np.array([factor,-factor])


def finish(item, shift, response):
    """Dual direct margins favor anatomical right. Marked margins favor screen right.

    The model adapter aligns both requests to these coordinates before averaging.
    None for a paid request records missing output, never an extra attempt.
    """
    opts = options_at(item,shift)
    k = item["kind"]
    if k == "native":
        require(isinstance(response,str) or response is None, "native letter")
        s = (response or "").strip().upper()
        return s if len(s)==1 and s in ascii_uppercase[:len(opts)] else ""
    if k in policy.PAID:
        if response is None:
            return ""
        values = np.asarray(response,dtype=float)
        require(values.shape == (2,) and np.isfinite(values).all(), "two aligned margins")
        vote = int(sign(values.mean()))*item["order"]
    else:
        require(response is None, "unexpected extra response")
        vote = item["vote"]
    return as_letter(item["options"],shift,vote)


def submission(rows, records, circular):
    """Restore original IDs after prediction and enforce exact roster before grading."""
    mapping = {r["uid"]:r["key"] for r in rows}
    require(len(rows) == len(mapping) == len(set(mapping.values())) and type(circular) is bool,
            "roster identity")
    expected = {(r["uid"],s):len(r["options"]) for r in rows
                for s in range(len(r["options"]) if circular else 1)}
    result = []
    for r in records:
        require(set(r) == {"uid","shift","prediction"} and type(r["shift"]) is int, "submission fields")
        key = (r["uid"],r["shift"])
        require(key in expected, "duplicate or unexpected prediction")
        n = expected.pop(key)
        value = r["prediction"]
        require(value == "" or value in tuple(ascii_uppercase[:n]), "canonical letter or abstention")
        result.append(dict(id=mapping[r["uid"]],shift=r["shift"],prediction=value))
    require(not expected, "missing prediction")
    return result
