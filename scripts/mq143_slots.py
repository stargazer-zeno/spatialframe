"""One-image four-slot adapter for MQ143 checks and future MQ141 call providers.

run consumes RGB, a question, four original strings, an optional RGB->joints
callback and the unmodified MQ141 provider. Keep IDs and other questions outside.
"""
import numpy as np

from mq8_vlm import CLASSES
from mq77_policy import require
from mq143_frames import SLOTS, directions
import mq141_requests as req

COLUMNS=(*CLASSES,"C","D")
LABELS="ABCD"
ARMS=("native","anonymous","mapped")


def prepare(question,options):
    require(type(question) is str and question.strip() and type(options) is list
            and len(options)==4 and all(type(x) is str and x.strip() for x in options),"four slots")
    part=None
    if options==SLOTS:
        words=question.lower().split()
        require(len(words)>2 and words[0]=="which" and words[1] in ("hand","foot","leg")
                and not req.api.SIDE.search(question),"side wording")
        part=words[1]
    else:
        directions(options)
    marked=[f"{a}. {s}" for a,s in zip(LABELS,options,strict=True)]
    return req.api.prepare(question,marked,"D1",None),part


def prompts(item,model,part=None,order=None,arm="native"):
    """Attach the side legend separately; preserve each original option and position."""
    direct,=req.api.requests(item,0,model)
    plain=req.runtime.visible(direct,None)["text"]
    if arm=="native":
        require(order is None,"unexpected order")
        return [plain]
    require(arm in ARMS and order in (-1,1) and part in req.api.PARTS,"marking")
    if arm=="anonymous":
        return [plain,plain]
    result=[]
    for swap in (0,1):
        a,b=(("left","right"),("right","left"))[int(order<0)^swap]
        result.append(f"Red marks the person's {a} {part}. Blue marks the person's {b} {part}.\n"+plain)
    return result


def specs(item,model,arm,part,rgb,frame):
    bill=dict(frame=0,frame_failed=0)
    def direct(reason):
        text,=prompts(item,model)
        return [dict(text=text,xy=None,swap=None,n=4)],reason,bill
    if arm=="native" or not part:
        return direct("native" if arm=="native" else "outside")
    bill["frame"]=1
    try:
        points=frame(rgb)
    except req.api.ObservationUnavailable:
        bill["frame_failed"]=1
        return direct("unavailable")
    # L and X use the same frozen two-candidate extraction and no extra sensors.
    d=req.api.policy.dispatch(item["question"],part,rgb.size,points,None,None,None,"L")
    if d["kind"]=="direct":
        return direct("no_pair")
    require(d["kind"]=="original" and len(d["xy"])==2 and d["xy"][0][0]<d["xy"][1][0],
            "unexpected markers")
    texts=prompts(item,model,part,d["order"],arm)
    return [dict(text=t,xy=d["xy"],swap=i,n=4) for i,t in enumerate(texts)],arm,bill


def decode(item,part,scores):
    """Use native four-way logit means. A local miss never buys another attempt."""
    require(len(scores) in (1,2),"requests")
    for v in scores:
        if v is not None:
            require(isinstance(v,(tuple,list)) and len(v)==12 and
                    all(type(x) in (int,float) for x in v) and np.isfinite(v).all(),"score columns")
    if any(v is None for v in scores):
        return dict(letter="",state="unavailable",logits=None)
    mean=np.mean(scores,axis=0,dtype=np.float64)
    letter=req.runtime.decode(item,0,[mean])
    state=("tie" if not letter else "unknown" if part and letter in "CD" else "selected")
    return dict(letter=letter,state=state,logits=mean[[0,1,10,11]].tolist())


REVISIONS={
    "q4":"851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "q8":"0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    "iv":"9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79",
}


def columns(model):
    require(model in REVISIONS,"model")
    words=([5247,2282,5791,1246,5844,1114,10025,11855] if model=="q4" else
           [5415,2359,5979,1291,6033,1151,10331,12203])
    return [32,33,*words,34,35]


def run(rgb,question,options,model,arm,backend,frame=None):
    """One attempt per planned input, using (call, config) from mq141_capture."""
    require(arm in ARMS and rgb.mode=="RGB","arm or image")
    call,cfg=backend
    require(cfg["ids"]==columns(model) and cfg["revision"]==REVISIONS[model],"output head")
    item,part=prepare(question,options)
    jobs,route,bill=specs(item,model,arm,part,rgb,frame)
    views={}
    payload=[]
    for i,spec in enumerate(jobs):
        views[i]=req.runtime.render(rgb,spec)
        payload.append(dict(view=i,spec=dict(text=spec["text"])))
    bill.update(requests=len(jobs),failed=0)
    try:
        raw,tokens,fees=call(views,payload)
    except req.api.ObservationUnavailable:
        bill["failed"]=len(jobs)
        raw,tokens,fees=[None]*len(jobs),None,None
    else:
        require(len(raw)==len(tokens)==len(jobs) and all(type(t) is int and t>0 for t in tokens)
                and fees["calls"]>0 and fees["padded"]>=sum(tokens),"provider bill")
        bill["failed"]=sum(v is None for v in raw)
    result=decode(item,part,raw)
    return dict(**result,route=route,bill=bill,raw=raw,tokens=tokens,fees=fees,
                views=[req.pixels(v) for v in views.values()],requests=jobs)


def submit(roster,records):
    """Restore both official key fields. A missing row is not a model abstention."""
    rows=[dict(uid=r["uid"],key=tuple(r["key"]),options=r["options"]) for r in roster]
    require(all(type(r["uid"]) is int and len(r["key"])==2 and len(r["options"])==4
                for r in rows),"roster format")
    require(all(type(x["uid"]) is int and x["shift"]==0 for x in records),"original order")
    return [dict(task_type=v["id"][0],id=v["id"][1],prediction=v["prediction"])
            for v in req.api.submission(rows,records,False)]
