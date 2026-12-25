"""Aggregate MQ13 after sealing both raw score arrays. No inference.

From root run mq13_read.py RUN NEW_JSON. RUN contains plan/ and gpu/<model>/.
Use semantic option codes, paired scene-proxy resampling and strict tie handling.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from mq8_data import checked, digest, dump
from mq10_crops import REVISIONS
from mq13_data import CELLS, LETTERS, MODES, SEED, TRAIN


def load_scores(run, name):
    root = run/"gpu"/name
    seal = json.loads((root/"seal.json").read_bytes())
    for filename, h in seal["files"].items():
        assert digest(root/filename) == h
    cfg = json.loads((root/"config.json").read_bytes())
    assert cfg["model"] == name and cfg["revision"] == REVISIONS[name]
    assert cfg["labels"] == list(LETTERS) and cfg["jobs"] == digest(run/"plan/public.jsonl")
    values = checked(root,"logits.jsonl","seal.json")
    assert len(values) == seal["n"] == 1536
    assert [v["index"] for v in values] == list(range(1536))
    return np.array([v["scores"] for v in values], dtype=np.float64)


def targets(run):
    plan = run/"plan"
    for name in ("public","labels"):
        seal = json.loads((plan/(name+".seal.json")).read_bytes())
        assert seal["train"] == TRAIN and seal["n"] == 1536
        assert seal["code"] == digest(Path(__file__).with_name("mq13_data.py"))
        for file, h in seal["files"].items():
            assert digest(plan/file) == h
    labels = checked(plan,"labels.jsonl","labels.seal.json")
    assert len(labels) == 1536
    for i, l in enumerate(labels):
        group, rest = divmod(i, 48)
        m, j = divmod(rest, 8)
        assert (l["group"], l["cluster"], l["mode"]) == (group, group//2, MODES[m])
        assert (l["view"],l["side"]) == CELLS[j]
        source = labels[group*48+2*(l["source_view"]-1)+j%2]
        assert source["original"] == l["source"] and source["gold"] == l["gold"]
        assert sorted(l["ordered"]) == [0,1,2,3]
    y = np.array([r["gold"] for r in labels]).reshape(32,6,8)
    order = np.array([r["ordered"] for r in labels]).reshape(32,6,8,4)
    assert (y[:,:5] == y[:,0:1]).all()
    assert (order[:,4] == np.roll(order[:,0],-1,axis=-1)).all()
    assert (order[:,5] == order[:,0]).all()
    assert ((y[:,0] != y[:,5]).sum(1) == 4).all()
    # Each viewpoint's left object is the opposite viewpoint's right object.
    assert (y[:,0,::2] == np.roll(y[:,0,1::2],2,axis=1)).all()
    assert all(sorted(r.tolist()) == [0,0,1,1,2,2,3,3] for r in y[:,0])
    return y, order


def decisions(scores, order):
    assert np.isfinite(scores).all() and scores.shape == order.shape
    k = scores.argmax(-1)
    tie = (scores == scores.max(-1,keepdims=True)).sum(-1) != 1
    obj = np.take_along_axis(order,k[...,None],axis=-1)[...,0]
    return np.where(tie,-1,obj), np.where(tie,-1,k)


def stats(pred, gold):
    good = pred == gold
    x, y = pred[:,::2], np.roll(pred[:,1::2],2,axis=1)
    return dict(n=int(gold.size), correct=int(good.sum()), unresolved=int((pred < 0).sum()),
                eight=int(good.all(1).sum()), group_hits=np.bincount(good.sum(1),minlength=9).tolist(),
                left=int(good[:,::2].sum()), right=int(good[:,1::2].sum()),
                two_sides=int((good[:,::2] & good[:,1::2]).sum()),
                same_object_consistent=int(((x == y) & (x >= 0)).sum()),
                same_object_both=int((good[:,::2] & np.roll(good[:,1::2],2,axis=1)).sum()))


def compare(a, b, draws):
    # Ordered arrays [group, question], two groups per cluster.
    assert a.shape == b.shape and len(a)%2 == 0
    z = (a.astype(float) - b).reshape(len(a)//2,-1).mean(1)
    lo, hi = np.percentile(z[draws].mean(1)*100,[2.5,97.5])
    return dict(full_only=int((a & ~b).sum()), control_only=int((b & ~a).sum()),
                both=int((a & b).sum()), neither=int((~a & ~b).sum()),
                clusters_win=int((z>0).sum()), clusters_lose=int((z<0).sum()),
                delta_pp=float(100*z.mean()), ci_pp=[float(lo),float(hi)])


def transitions(p, q, y, z, mask):
    valid = (p >= 0) & (q >= 0)
    exact = (p == y) & (q == z)
    changed = valid & (p != q)
    return dict(n=int(mask.sum()), original=int(((p == y)&mask).sum()),
                transformed=int(((q == z)&mask).sum()), both=int((exact&mask).sum()),
                changed=int((changed&mask).sum()),
                changed_not_both_correct=int((changed&mask&~exact).sum()),
                exact_when_unchanged=int((exact & mask & ~changed).sum()),
                both_valid=int((valid&mask).sum()))


def evaluate(scores,y,order):
    objects, letters = decisions(scores.reshape(order.shape),order)
    groups = {}
    for j,m in enumerate(MODES):
        s = stats(objects[:,j],y[:,j])
        s["letters"] = [int((letters[:,j] == v).sum()) for v in range(4)]
        groups[m] = s
    hits = objects == y
    draws = np.random.default_rng(SEED).integers(0,16,size=(10000,16))
    paired = {m:compare(hits[:,0],hits[:,j],draws) for j,m in enumerate(MODES) if 1 <= j <= 3}
    change = y[:,0] != y[:,5]
    swapped = {k:transitions(objects[:,0],objects[:,5],y[:,0],y[:,5],mask)
               for k,mask in (("change",change),("hold",~change))}
    a,b = objects[:,0],objects[:,4]
    roll = dict(same_semantic=int(((a==b)&(a>=0)).sum()),
                same_letter=int(((letters[:,0]==letters[:,4])&(a>=0)).sum()),
                both=int((hits[:,0] & hits[:,4]).sum()),
                groups_both=int((hits[:,0] & hits[:,4]).all(1).sum()))
    visual = all(r["delta_pp"]>0 and r["ci_pp"][0]>0 for r in paired.values())
    robust = all(2*v["both"] > v["n"] for v in swapped.values())
    return dict(modes=groups, paired=paired, swap=swapped, roll=roll,
                visual_gain=visual, switch_screen=robust)


def score(run):
    outputs = {name:load_scores(run,name) for name in REVISIONS}
    y, order = targets(run)
    models = {name:evaluate(scores,y,order) for name,scores in outputs.items()}
    base = (order[:,0] == y[:,0,:,None]).sum((0,1)).tolist()
    return dict(models=models, fixed_letter_hits=base, expected_uniform=64,
                visual_gain=all(r["visual_gain"] for r in models.values()),
                pilot_gate=all(r["visual_gain"] and r["switch_screen"] for r in models.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    a = parser.parse_args()
    result = score(a.run)
    dump(a.output,result)
    print(a.output.resolve(), "visual_gain", result["visual_gain"], "pilot_gate", result["pilot_gate"])
    for model, obj in result["models"].items():
        print(model, "MindCube train /256 and /32", {m:(v["correct"],v["eight"]) for m,v in obj["modes"].items()})
        print("full minus controls, pp", {m:v["delta_pp"] for m,v in obj["paired"].items()})
        print("swap paired correctness /128", {k:v["both"] for k,v in obj["swap"].items()})
