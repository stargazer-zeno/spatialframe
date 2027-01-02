"""Post-score diagnostic for MQ210. Use MQ181 RUN SCORE_PIN NEW_JSON.

Count shared failures, subject-link overlaps and fold disagreements. Never
use answer-dependent bounds for inference or to select a method.
"""
from pathlib import Path
import sys
import numpy as np
from mq150_data import array
from mq180_data import receipt, require, same, sign, dump
from mq210_score import TAGS, NAMES, code
from mq210_check import archive, code as locked
from mq210_apply import code as applied


def diagnostic(base,folder,pin,out):
    archive(base)
    bp = receipt(folder/"scored",pin,code())["parent"]
    ap = receipt(folder/"blind",bp,locked())["parent"]
    receipt(folder/"apply",ap,applied())
    hits = array(folder/"scored/hits.npz")
    new = array(folder/"apply/margins.npz")["batch"]
    prior = array(base/"apply/margins.npz")["batch"]
    changed = []
    result = {}
    for tag,sl in zip(TAGS,(slice(0,67),slice(67,85)),strict=True):
        d = array(base/"panel"/(tag+".npz"))
        b = array(folder/"blind"/(tag+".npz"))
        ix = d["main"]
        h = hits[tag][ix,:,0]
        require((b["tools"]!=0).all(),"two answered choices required")
        record = {}
        for prefix in ("","D","S","G"):
            i,j = [NAMES.index(prefix+k) for k in ("B","C")]
            dif = b["tools"][:,i]!=b["tools"][:,j]
            same(dif,h[:,i]!=h[:,j])
            record[prefix or "old"] = dict(
                body_only=int((h[:,i]&dif).sum()),camera_only=int((h[:,j]&dif).sum()),
                both_right=int((h[:,i]&h[:,j]).sum()),both_wrong=int((~h[:,i]&~h[:,j]).sum()),
                both_wrong_full_right=int((~h[:,i]&~h[:,j]&h[:,-1]).sum()),
                any_right=int((h[:,i]|h[:,j]).sum()))
        new_flip = sign(new[:,sl,0])!=sign(prior[:,sl,2,1])
        change = (b["tools"][:,0]!=b["tools"][:,6])
        changed.append(set(d["group"][ix[change]]))
        result[tag] = dict(n=len(ix),choices=record,individual_changes=int(new_flip.sum()),
            at_least_one_fold=int(new_flip.any(0).sum()),pooled_changes=int(change.sum()),
            changed_and_linked=int((change&~d["unlinked"]).sum()),
            all_body_wrong=int((~h[:,[0,2,4,6]]).all(1).sum()))
    result["common_changed_groups"] = len(changed[0]&changed[1])
    dump(out,result)
    for k,v in result.items():
        print(k,v)


if __name__=="__main__":
    base,run,pin,out = sys.argv[1:]
    diagnostic(Path(base),Path(run),pin,Path(out))
