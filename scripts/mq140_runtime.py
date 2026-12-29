"""Model-agnostic execution of MQ139, used by mq140_replay and archive adapters.

A provider sees only the visible prompt and optional marks. A callback must return
unrotated slot logits for that actual request, or explicitly signal a local miss.
Bookkeeping is external to the decision and never selects an answer.
"""
from collections import Counter
import numpy as np

from mq16_features import prompt
from mq31_chains import prompt as action
from mq8_vlm import tag
from mq77_policy import require
import mq139_native as api


def measure(question,options,arm,frame,depth,detect,crop):
    """Keep attempted tool charges even if a local data failure triggers fallback."""
    bill = Counter()
    def call(name,fn,*args):
        bill[name] += 1
        if name=="detection":
            bill["categories"] += 1+int(bool(args[0]["noun"]))
        try:
            return fn(*args)
        except api.ObservationUnavailable:
            bill["failed"]+=1
            raise
    callbacks = api.observe(lambda:call("frame",frame),lambda:call("depth_pairs",depth),
        lambda req:call("detection",detect,req),lambda i,b:call("crop",crop,i,b))
    item = api.prepare(question,options,arm,callbacks)
    if "use" in item:
        use = item["use"]
        require([bill["frame"],bill["depth_pairs"]*2,bill["categories"],bill["crop"]] ==
                [use["frame"],use["depth"],use["detector"],len(use["boxes"])], "unbilled tools")
    return item,bill


def visible(job,part):
    """The only inputs passed to the language model are rendered pixels and text."""
    if "options" in job:
        require(set(job)=={"question","options"}, "unexpected direct fields")
        return dict(text=prompt(job,"native"),xy=None,swap=None,n=len(job["options"]))
    require(set(job) in ({"question","xy","swap"},{"question","xy","swap","order"})
            and type(job["swap"]) is bool and part in api.PARTS, "unexpected marking")
    q = job["question"]
    swap = int(job["swap"])
    text = (q+"\nIdentify the hand by the color of the ring on it. Respond with a single color word."
            if part=="hand" else action(q,part))
    if "order" in job:
        require(job["order"] in (-1,1), "side mapping")
        idx = int(job["order"]<0)^swap
        a,b = (("left","right"),("right","left"))[idx]
        line = f"\nRed marks the person's {a} {part}. Blue marks the person's {b} {part}."
        text = q+line+text[len(q):]
    return dict(text=text,xy=job["xy"],swap=swap,n=0)


def render(rgb,spec):
    return tag(rgb,spec["xy"],spec["swap"]) if spec["xy"] else rgb


def decode(item,shift,packets):
    """Accept ordered [A,B,Left,left,Right,right,Red,red,Blue,blue,(C,D)] arrays."""
    expected = 1 if item["kind"]=="native" else 2 if item["kind"] in api.policy.PAID else 0
    require(len(packets)==expected, "response count")
    if not expected:
        return api.finish(item,shift,None)
    if any(p is None for p in packets):
        return ""
    data = np.asarray(packets,float)
    require(data.shape in ((expected,10),(expected,12)) and np.isfinite(data).all(), "raw logits")
    if expected==1:
        four = len(item["options"])==4
        require(not four or data.shape[1]==12, "missing C and D")
        slots = data[0,[0,1,10,11] if four else [0,1]]
        top = np.flatnonzero(slots.max()-slots>1e-12)
        answer = "ABCD"[slots.argmax()] if len(top)==len(slots)-1 else ""
        return api.finish(item,shift,answer)
    delta = (data[:,1]-data[:,0] if item["kind"]=="direct" else
             np.logaddexp(data[:,8],data[:,9])-np.logaddexp(data[:,6],data[:,7]))
    return api.finish(item,shift,api.align(item,shift,delta))


def execute(item,model,provider):
    """Return a letter per requested shift and a ledger per shift, never a label."""
    results, bills, cache = [],[],{}
    for shift in range(len(item["options"])):
        ledger = Counter()
        packets = []
        for job in api.requests(item,shift,model):
            spec = visible(job,item["part"])
            key = (spec["text"],spec["swap"],repr(spec["xy"]),spec["n"])
            ledger["inputs"] += 1
            if key not in cache:
                ledger["unique"] += 1
                try:
                    values,tokens,tiles = provider(spec)
                    require(type(tokens) is int and tokens>0 and type(tiles) is int and tiles>=0, "cost")
                    require(values is not None,"missing model response")
                    cache[key] = values,tokens,tiles
                except api.ObservationUnavailable:
                    ledger["failed"] += 1
                    cache[key] = None,0,0
            values,tokens,tiles = cache[key]
            packets.append(values)
            ledger["tokens"] += tokens
            ledger["tiles"] += tiles
        results.append(decode(item,shift,packets))
        bills.append(ledger)
    return results,bills
