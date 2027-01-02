"""Score joint substitution for MQ211 after the predictions have been sealed.

Each row represents two independent image inputs at the same timestamp.
The eight-item score fixes the original geometric ankle output in every arm.
"""
import numpy as np
from mq205_stats import paired,counts,hit
from mq209_stats import interval,events
from mq211_lock import NAMES,require,same

AXES = ("body","camera")
ROUTES = ("center","largest","projection")


def switches(ankle,knee,a,b):
    """Cross-tabulate old and new correctness conditional on true sign change."""
    require(ankle.shape==knee.shape==a.shape==b.shape and
            all(np.isin(x,[-1,0,1]).all() for x in (ankle,knee,a,b)),"choices")
    ca,cb = hit(ankle,a),hit(knee,b)
    answered = (ankle*knee!=0)
    d = a*b
    out = {}
    for kind,sgn in (("reverse",-1),("same",1),("tie",0)):
        m = (d==sgn)
        ok = m&answered
        changes = ok&(ankle!=knee)
        result = dict(n=int(m.sum()),right=int((ok&ca&cb).sum()),
                      wrong=int((ok&~ca&~cb).sum()),only_ankle=int((ok&ca&~cb).sum()),
                      only_knee=int((ok&~ca&cb).sum()),missing=int((m&~answered).sum()),
                      changed=int(changes.sum()),knee_right=int((m&cb).sum()),
                      copied_right=int((m&hit(ankle,b)).sum()))
        same(result["n"],sum(result[k] for k in ("right","wrong","only_ankle","only_knee","missing")))
        if sgn:
            same(result["changed"],result["right"]+result["wrong"] if sgn<0
                 else result["only_ankle"]+result["only_knee"])
        out[kind] = result
    return out


def compare(z,y,ankle,batch):
    require(z.shape==(len(NAMES),273,2,2) and y.shape==ankle.shape==(273,2,2),"layout")
    same(batch,np.tile([65]*5+[130]*10+[78]*6,13))
    passed = events(z,y)
    anchor = z[1]
    original = hit(anchor,ankle).all((1,2))
    four = passed[:,:,0]
    eight = four&original[None]
    methods,changes,tests = {},{},{}
    for i,key in enumerate(NAMES):
        row = counts(z[i],y)
        row["eight"] = int(eight[i].sum())
        row["batches"] = [int(four[i,batch==n].sum()) for n in (65,130,78)]
        row["subjects"] = four[i].reshape(13,21).sum(1).tolist()
        row["switch"] = {label:switches(anchor[:,:,j],z[i,:,:,j],ankle[:,:,j],y[:,:,j])
                         for j,label in enumerate(AXES)}
        methods[key] = row
    for i in range(1,len(NAMES)):
        label = NAMES[i]
        changes[label] = paired(four[0],four[i])
        tests[label] = interval(four[0].astype(int)-four[i])
    for label,v in (("body",passed[:,:,1]),("camera",passed[:,:,2]),("eight",eight)):
        changes[label] = paired(v[0],v[1])
        tests[label] = interval(v[0].astype(int)-v[1])
    return dict(methods=methods,changes=changes,tests=tests,ankle_four=int(original.sum()))


def describe(z,y,ankle,batch):
    require(z.shape==(len(NAMES),3,273,2,2),"three routes")
    result = {key:compare(z[:,k],y,ankle,batch) for k,key in enumerate(ROUTES)}
    result["primary"] = result["center"]["tests"]["copy"]
    return result
