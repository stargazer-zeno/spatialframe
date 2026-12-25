"""Read sealed VLM outputs for the student and score scripts. No target labels here."""
import json
import numpy as np
from mq8_data import checked, digest


def read_scores(run, location, external=False):
    config=json.loads((location/"config.json").read_bytes())
    assert config["external"] == external
    assert config["labels"] == ["A","B","Left","left","Right","right","Red","red","Blue","blue"]
    assert config["public"]==digest(run/"public.jsonl")
    assert config["regions"]==digest(run/"regions.jsonl")
    seal=json.loads((location/"seal.json").read_bytes())
    for name,h in seal["files"].items():
        assert digest(location/name)==h
    rows=checked(run,"public.jsonl","inputs.seal.json")
    ids=[r["id"] for r in rows]
    n=len(ids)
    assert len(set(ids))==seal["n"]==n
    points=checked(run,"regions.jsonl","pose.seal.json")
    assert [r["id"] for r in points]==ids
    use=np.array([bool(r["points"]) for r in points])
    seen=set()
    ans=np.full((n,2),np.nan)
    words=np.full((n,4),np.nan)
    colors=np.zeros((n,2,2))
    for entry in checked(location,"logits.jsonl","seal.json"):
        i=ids.index(entry["id"])
        mode=entry["view"]
        assert (i,mode) not in seen
        seen.add((i,mode))
        v=np.array(entry["scores"])
        assert v.shape==(10,) and np.isfinite(v).all()
        shift=int(mode[-1])
        idx=i
        if mode.startswith("choice") and not external:
            assert shift in (0,1)
            ans[i,shift]=int(v[1]>v[0]) ^ shift
        elif mode.startswith("word") and not external:
            assert shift in range(4)
            idx=(i+shift*n//4)%n
            words[i,shift]=np.logaddexp(*v[4:6])-np.logaddexp(*v[2:4])
        else:
            assert use[i] and shift in (0,1) and mode[:-1] in ["act","idn"]
            colors[i,int(mode.startswith("idn")),shift]=((-1)**shift)*(
                np.logaddexp(*v[8:10])-np.logaddexp(*v[6:8]))
        assert entry["image_id"]==ids[idx]
    assert len(seen)==seal["inputs"]==int(4*use.sum()+(0 if external else 6*n))
    if not external:
        assert np.isfinite(words).all() and np.isfinite(ans).all()
    return rows,use,ans,words,colors


def targets(rows, data):
    from mq8_data import read
    g={r["id"]:r for r in read(data/"train_gold.jsonl")}
    assert all(g[r['id']]['n']==2 for r in rows)
    return np.array(["AB".index(g[r['id']]['answer']) for r in rows],dtype=int)


def teacher(run, ids, use):
    labels=checked(run,"teacher.jsonl","pose.seal.json")
    assert ids==[r["id"] for r in labels]
    z=np.array([-1 if s["left_index"] is None else s["left_index"] for s in labels])
    assert np.array_equal(use,z>=0)
    assert np.isin(z,[-1,0,1]).all()
    return z
