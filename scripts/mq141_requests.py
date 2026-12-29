"""Build visible requests and native submissions for MQ141 preflight and live capture.

The caller provides image-bound observations. No file names or identifiers are
part of the model input. Within each question deduplicate exact pixels and text.
"""
from hashlib import sha256
from io import BytesIO
import json
from PIL import Image
from mq77_policy import require
from mq139_inventory import pinned
import mq139_native as api
import mq140_runtime as runtime


def image(assets,row):
    data=pinned(assets/row["image"],row["sha"])
    with Image.open(BytesIO(data)) as im:
        return im.convert("RGB")


def checksum(value):
    return sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def pixels(rgb):
    return checksum([rgb.size,sha256(rgb.tobytes()).hexdigest()])


def signature(spec):
    return checksum(spec)


def decisions(row,run=None):
    # Preflight cannot infer the outcome of a tool which has not been run.
    arms=api.ARMS if run is not None or not row["part"] else ("D1","D2")
    return {a:api.prepare(row["question"],row["options"],a,run) for a in arms}


def jobs(row,items,model,rgb):
    pack,indices={},{}
    for arm,item in items.items():
        require(arm==item["arm"] and item["question"]==row["question"] and
                list(item["options"])==row["options"],"question binding")
        for s in range(len(row["options"])):
            for req in api.requests(item,s,model):
                spec=runtime.visible(req,item["part"])
                key=signature(spec)
                if key in indices:
                    continue
                view=pixels(runtime.render(rgb,spec))
                h=checksum([view,spec["text"]])
                pack.setdefault(h,dict(view=view,spec=spec))
                indices[key]=h
    require(len(pack)>=len(row["options"]),"distinct direct inputs")
    return dict(unique=pack,index=indices)


def materialize(assets,row,requests):
    rgb=image(assets,row)
    pictures={}
    for key,x in requests["unique"].items():
        spec=x["spec"]
        require(key==checksum([x["view"],spec["text"]]),"request key")
        if x["view"] not in pictures:
            im=runtime.render(rgb,spec)
            require(pixels(im)==x["view"],"render")
            pictures[x["view"]]=im
    return pictures


def decode(items,requests,packets,model):
    require(set(packets)==set(requests["unique"]),"incomplete capture")
    def fetch(spec):
        x=packets[requests["index"][signature(spec)]]
        return x["scores"],x["tokens"],x["tiles"]
    result={}
    for a,item in items.items():
        answers,fees=runtime.execute(item,model,fetch)
        result[a]=dict(answers=answers,fees=[dict(b) for b in fees])
    return result


def submissions(rows,answers):
    require(len(rows)==len(answers) and all(set(z)==set(api.ARMS) for z in answers),"panel")
    out={}
    for arm in api.ARMS:
        records=[dict(uid=r["uid"],shift=s,prediction=p)
                 for r,x in zip(rows,answers,strict=True) for s,p in enumerate(x[arm]["answers"])]
        out[arm]=dict(original=api.submission(rows,[v for v in records if v["shift"]==0],False),
                      circular=api.submission(rows,records,True))
    return out
