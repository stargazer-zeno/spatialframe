"""Aggregate MQ212 two-view scores and common-anchor switches after locking."""
import numpy as np
from mq205_stats import paired,hit
from mq209_stats import interval
from mq211_stats import switches,ROUTES
from mq212_lock import NAMES,require,same

TASKS = ("AB","AC","KC","KB")


def compare(z,y,batch):
    require(z.shape==(len(NAMES),273,2,4) and y.shape==(273,2,4),"layout")
    same(batch,np.tile([65]*5+[130]*10+[78]*6,13))
    correct = hit(z,y)
    two = correct.all(2)
    eight = two.all(2)
    body = two[...,3]
    anchor = z[7]
    methods,changes,tests = {},{},{}
    for i,key in enumerate(NAMES):
        row = dict(missing=int((z[i]==0).sum()),eight=int(eight[i].sum()),
                   knee_four=int(two[i,:,2:].all(1).sum()),
                   both_body=int(two[i,:,[0,3]].all(0).sum()))
        for j,task in enumerate(TASKS):
            row[task] = dict(views=int(correct[i,:,:,j].sum()),both=int(two[i,:,j].sum()),
                             missing=int((z[i,:,:,j]==0).sum()))
        row["batches"] = [int(body[i,batch==n].sum()) for n in (65,130,78)]
        row["subjects"] = body[i].reshape(13,21).sum(1).tolist()
        row["switch"] = {label:switches(anchor[:,:,a],z[i,:,:,b],y[:,:,a],y[:,:,b])
                         for label,a,b in (("body",0,3),("camera",1,2))}
        methods[key] = row
        if i:
            changes[key] = paired(body[0],body[i])
            tests[key] = interval(body[0].astype(int)-body[i])
    changes["eight"] = paired(eight[0],eight[1])
    tests["eight"] = interval(eight[0].astype(int)-eight[1])
    return dict(methods=methods,changes=changes,tests=tests)


def describe(z,y,batch):
    require(z.shape==(len(NAMES),3,273,2,4),"routes")
    result = {key:compare(z[:,k],y,batch) for k,key in enumerate(ROUTES)}
    result["primary"] = result["center"]["tests"]["direct"]
    return result
