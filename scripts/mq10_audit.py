"""Audit P0 cached action scores, matching sensitivity and image-position controls.

Run python scripts/mq10_audit.py PREVIOUS PRIMARY NEW_JSON. Reads mq8 seals and
the P0 evidence replay. Uses every maximum non-reusing match per exact noun.
"""
import argparse
from collections import defaultdict
from itertools import permutations, product
import json
from pathlib import Path
import numpy as np
from mq8_data import digest, read, checked
from mq8_visor import center


def options(x,y):
    if len(x)>len(y):
        return [tuple((i,j) for j,i in p) for p in options(y,x)]
    return [tuple(zip(x,seq)) for seq in permutations(y,len(x))]


def audit(prev,primary):
    data = read(prev/"visor/frames.jsonl")
    meta = json.loads((primary/"metrics.json").read_bytes())
    rows = checked(primary,"public.jsonl","seal.json")
    labels = checked(primary,"labels.jsonl","seal.json")
    assert [r["id"] for r in rows]==[r["id"] for r in labels]
    assert not {r["sha"] for r,l in zip(rows,labels) if l["source"]=="mirror"} & {
        r["sha256"] for r in data}
    assert digest(prev/"visor/frames.jsonl")==json.loads((prev/"visor/inputs.seal.json").read_bytes())["source"]
    byname = defaultdict(lambda:[[],[]])
    for i,r in enumerate(data):
        byname[r["object_name"]][int(r["contact_side"]=="right")].append(i)
    possibilities = [options(x,y) for x,y in byname.values() if x and y]
    all_ix = np.array([sum((list(t) for t in group),[]) for group in product(*possibilities)])
    results = dict(possibilities=len(all_ix))
    with np.load(primary/"replay.npz",allow_pickle=False) as arrays:
        subset = arrays["visor"].reshape(-1,2)
        assert any(set(map(tuple,s))==set(map(tuple,subset)) for s in all_ix)
        same = np.array([data[i]["participant"]==data[j]["participant"] for i,j in subset])
        assert int(same.sum())==meta["same_person"]
        for m in ("q8","q4"):
            source = prev/(m+"_vis")
            out = checked(source,"logits.jsonl","seal.json")
            logits = {(r["id"],r["view"]):r["scores"] for r in out}
            decisions = []
            for r in data:
                p = []
                for j in range(2):
                    s = np.array(logits[r["id"],"act"+str(j)])
                    color = np.exp(s[6:10]-max(s[6:10])).reshape(2,2).sum(1)
                    assert color[0]!=color[1]
                    p.append(int(color.argmax())^j)
                decisions.append(p)
            pred = np.array(decisions)
            assert np.array_equal(pred[subset.ravel()],arrays[m+"_match"]>0)
            stable = ((pred[subset]==np.arange(2)[None,:,None]).all((1,2)))
            assert int(stable.sum())==meta[m]["same_word"]["strict"]
            joint = (pred[all_ix]==np.arange(2)[None,None,:,None]).all((2,3)).sum(1)
            ma = arrays[m+"_action"]
            mi = arrays[m+"_identity"]
            same_actions = (ma[:,0]*ma[:,1])>0
            same_id = (mi[:,0]*mi[:,1])>0
            results[m] = dict(strict_range=[int(joint.min()),int(joint.max())],
                              strict_hist={str(int(k)):int(sum(joint==k)) for k in np.unique(joint)},
                              same_person=[int(stable[same].sum()),int(same.sum())],
                              different_person=[int(stable[~same].sum()),int((~same).sum())],
                              stable_action_unstable_identity=int((same_actions & ~same_id).sum()))
        points = np.array([[center(data[i][key+"_box"]) for key in ("left","right")]
                           for i in subset.ravel()])
        mid = np.array([[data[i]["width"]/2,data[i]["height"]/2] for i in subset.ravel()])
        controls = dict(always_left=np.tile([0,1],(len(points),1)),
                        top=points[:,:,1],central=np.linalg.norm(points-mid[:,None,:],axis=-1))
        results["position"] = {}
        for k,c in controls.items():
            truth = np.tile([0,1],len(subset))
            hits = (c.argmin(1)==truth) & (c[:,0]!=c[:,1])
            results["position"][k] = dict(hit=int(hits.sum()),joint=int(hits.reshape(-1,2).all(1).sum()))
    return results


if __name__=="__main__":
    from mq8_data import dump
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prev",type=Path)
    p.add_argument("primary",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    result = audit(a.prev,a.primary)
    dump(a.output,result)
    print(json.dumps(result))
