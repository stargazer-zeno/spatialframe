"""Recount camera pairs, candidate inclusion and the origin of C to D changes.

python -B scripts/mq189_audit.py CAPTURE MEASURE BLIND SCORED SCORE_PIN NEW_JSON
Post hoc identity audit only. It does not select a new box or change outcomes.
"""
import argparse
from pathlib import Path
import math

import numpy as np
from mq188_media import json_at
from mq188_data import write, receipt, array, same, require
from mq189_capture import code as captured
from mq189_measure import code as measured, JOINTS
from mq189_lock import code as locked, CELLS, ORDER, NAMES
from mq189_score import code


def audit(capture,measure,blind,scored,pin,path):
    s = receipt(scored,pin,code())
    b = receipt(blind,s["parent"],locked())
    a = receipt(measure,b["parent"],measured())
    receipt(capture,a["capture"],captured())
    rows = json_at(capture/"observations.json")
    x = array(measure/"observations.npz")
    z = array(blind/"blind.npz")["pred"]
    y = array(scored/"targets.npz")["target"]
    r = json_at(scored/"results.json")
    same(r["methods"],NAMES)
    flags,closest,unique = [],[],0
    for i,row in enumerate(rows):
        ref = x["uv"][0,i]
        u,v = ref[2:4].mean(0)
        matches,errors = [],{}
        regions = row["boxes"][1:]
        areas = [(c-a)*(d-b) for a,b,c,d in regions]
        j = row["choices"]["largest"][0]
        if j is not None:
            require(1<=len(areas)<=8 and areas[j-1]==max(areas)
                    and areas.count(max(areas))==1,"selected box")
        for m,(l,t,h,f) in enumerate(regions,1):
            if l<=u<h and t<=v<f:
                matches.append(m)
            pts = [row["joints"][m][q] for q in JOINTS]
            if all(0<=p<3840 and 0<=q<2160 and w>=.5 for p,q,w in pts):
                errors[m] = sum(math.dist(o,p[:2]) for o,p in zip(ref,pts))/8
        if len(matches)==1 and matches[0] in errors and errors[matches[0]]==min(errors.values()):
            unique += 1
            closest.append(errors[matches[0]])
        flags.append(j is not None and j not in matches)
    flags = np.array(flags)
    same(flags.sum(),r["people"]["all"]["outside"])
    same(flags[::2].sum(),r["people"]["left"]["outside"])
    cases = 0
    for route,k in (("frame",1),("largest",2)):
        for w,label in enumerate(("main","half")):
            for tag in ORDER:
                p,q = [k if role=="P" else 0 for role in tag]
                obs = z[CELLS.index((p,q)),w]
                dest = r["crossed"][route][label]["counts"][tag]
                for m in range(len(NAMES)):
                    correct = [int(u[m]==v[m]) for u,v in zip(obs,y)]
                    present = [int(u[m]!=0) for u in obs]
                    for key,seq in (("single",correct),("available",present)):
                        same(dest[key][m],sum(seq))
                    for key,seq in (("both",correct),("paired",present)):
                        same(dest[key][m],sum(a*b for a,b in zip(seq[::2],seq[1::2])))
                    cases += 1
    def delta(mask):
        right = z[-1,0,mask]==y[mask]
        return dict(views=len(right),C=int(right[:,0].sum()),D=int(right[:,2].sum()),
                    gain=int((~right[:,0]&right[:,2]).sum()),loss=int((right[:,0]&~right[:,2]).sum()))
    other = np.array([row["choices"]["largest"][0] is None for row in rows])
    gains = {key:delta(mask) for key,mask in (("outside",flags),("inside",~flags&~other),("absent",other))}
    result = dict(views=len(rows),unique_covering_minimum=unique,
                  max_mean_offset_px=max(closest,default=None),cells_checked=cases,
                  counters_checked=cases*4,largest_main_change=gains,
                  direction_changes_outside=int(np.count_nonzero(
                      x["stable"][0,flags,0,:2]!=x["stable"][2,flags,0,:2])),
                  identity_verified=False,posthoc=True)
    write(path,result)
    print(result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("capture","measure","blind","scored","pin","path"):
        p.add_argument(k,type=str if k=="pin" else Path)
    audit(**vars(p.parse_args()))
