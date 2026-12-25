"""P0 offline audit. Run python scripts/mq10_evidence.py PREVIOUS NEW_OUTPUT.

Use the sealed mq8 run. No training. Write private anonymous prompts, separate
target rows and aggregate scores. See reports/mirrorqa_p0 for limitations.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from mq8_data import DATA, checked, digest, dump, read
from mq8_read import read_scores, targets
from mq8_visor import center
from mq8_contacts import box, choose


def contact_pairs(raw):
    groups = defaultdict(lambda:[[],[]])
    for i,r in enumerate(raw):
        hand = 0 if r["contact_side"]=="left" else 1
        assert r["contact_side"] in ("left","right")
        assert center(r["left_box"])[0]<center(r["right_box"])[0]
        groups[r["object_name"]][hand].append(i)
    def order(side):
        return sorted(side,key=lambda i:raw[i]["sha256"])
    pairs = [(a,b) for x,y in groups.values() for a,b in zip(order(x),order(y))]
    assert len(set(i for pair in pairs for i in pair))==2*len(pairs)
    return np.array(pairs,dtype=int)


def metrics(scores,y):
    # scores > 0 selects the second physical candidate, after undoing each display swap.
    margins = scores*(2*y[:,None]-1)
    stable = (margins>0).all(1)
    hit = margins.mean(1)>0
    change = np.prod(margins,axis=1)<0
    return dict(n=len(y),hit=int(hit.sum()),by_order=(margins>0).sum(0).tolist(),
                both=int(stable.sum()),changed=int(change.sum()),
                ties=int((margins.mean(1)==0).sum()),individual_ties=int((margins==0).sum()),
                both_wrong=int((margins<0).all(1).sum()),
                by_target=[[int(hit[y==k].sum()),int((y==k).sum())] for k in range(2)])


def paired(scores,y):
    assert len(y)%2==0 and np.all(y[::2]!=y[1::2])
    m = (scores*(2*y[:,None]-1)).reshape(-1,2,2)
    out = metrics(scores,y)
    good = m.mean(2)>0
    out.update(pairs=len(m),joint=int(good.all(1).sum()),
               strict=int((m>0).all((1,2)).sum()),neither=int((~good).all(1).sum()))
    return out


def mirror(prev,rows,points):
    base = Path('data/annotations/pipeline_1k_v1')
    pid = {r["image_sha256"]:r["pair_id"] for r in read(base/"inputs.jsonl")
           if r["split"]=="train" and r["frame"]=="body" and r["accepted"]}
    keep = {pid[r["sha"]] for r in rows if r["sha"] in pid}
    g = {r["pair_id"]:r["geometry"] for r in read(base/"review_geometry.jsonl")
         if r["pair_id"] in keep}
    counts = Counter()
    for i,r in enumerate(rows):
        item = g.get(pid.get(r["sha"]))
        if not item or not item.get("human_review"):
            continue
        fields = item["human_review"]["confirmed_fields"]
        if not fields["answerable"] or not fields["pair_verified"] or item["target_box"]!=fields["target_box"]:
            continue
        counts["reviewed"]+=1
        x,y,u,v = fields["target_box"]
        hits = [k for k,(px,py) in enumerate(points[i]["points"]) if x<=px<=u and y<=py<=v]
        if len(hits)!=1:
            counts["outside" if points[i]["points"] else "no_pair"]+=1
            continue
        yield i,hits[0],item["body_identity"].lower(),counts


def dual(raw):
    for i,r in enumerate(raw):
        if r["split"]!="train" or r["object_candidates"]!=2:
            continue
        src = Path(r["annotation_file"])
        assert digest(src)==r["annotation_sha256"]
        f = json.loads(src.read_bytes())["video_annotations"][r["frame_index"]]
        assert f["image"]["name"]==r["id"]+".jpg" and choose(f)[1]["mask_ids"]==r["mask_ids"]
        entities = {e["id"]:e for e in f["annotations"]}
        names = Counter(e["name"].strip().casefold() for e in entities.values())
        obj = [entities[entities[r["mask_ids"][side]]["in_contact_object"]] for side in ("left","right")]
        if not all(o["exhaustive"]=="y" and names[o["name"].strip().casefold()]==1 for o in obj):
            continue
        assert obj[0]["id"]!=obj[1]["id"]
        yield i,obj


def neighbor(points,size):
    # Move vertically by 40% of the short axis toward the other half.
    _,h = size
    edge = max(8,round(.40*min(size)))
    return [[x,y+edge if y<h/2 else y-edge] for x,y in points]


def distances(hands,objects):
    z = np.asarray(hands,float)[:,:,None,:]-np.asarray(objects,float)[:,None,:,:]
    d = np.linalg.norm(z,axis=-1)
    assert d.shape==(len(hands),2,2)
    return np.stack([(-1)**s*(d[:,s]-d[:,1-s]) for s in range(2)],axis=-1).reshape(-1,2)


def geometry(hands,objects,size):
    y = np.tile([0,1],len(hands))
    near = np.array([neighbor(p,d) for p,d in zip(hands,size)])
    other = np.roll(hands,-1,axis=0)
    assert np.all(size==size[0])
    flip = objects[:,0,0]>=objects[:,1,0]
    margin = distances(hands,objects)
    assert np.allclose(margin[:,0],-distances(hands[:,::-1],objects)[:,0])
    return dict(pairs=len(hands),conflict=int(flip.sum()),x_sort=int((~flip).sum()),
                nearest=paired(margin,y),neighbor=paired(distances(near,objects),y),
                rolled=paired(distances(other,objects),y),
                one_to_one=int(np.sum(margin[::2,0]<margin[1::2,0])),
                conflict_nearest=paired(margin[np.repeat(flip,2)],y[np.repeat(flip,2)]))


def serialize(folder,public,labels):
    order = sorted(range(len(public)),key=lambda i:public[i]["id"])
    assert len({r["id"] for r in public})==len(public)==len(labels)
    assert len({l["pair"] for l in labels if l['source']=="visor"})*2==sum(
        l['source']=="visor" for l in labels)
    for name,data in [("public",public),("labels",labels)]:
        with (folder/(name+".jsonl")).open("x") as f:
            for i in order:
                print(json.dumps(data[i],ensure_ascii=False),file=f)
    dump(folder/"seal.json",dict(code=digest(Path(__file__)),n=len(order),files={
        k:digest(folder/k) for k in ("public.jsonl","labels.jsonl")}))


def prepare(prev,out):
    from PIL import Image
    vis = prev/"visor"
    assert digest(vis/"frames.jsonl")==json.loads((vis/"inputs.seal.json").read_bytes())["source"]
    raw = read(vis/"frames.jsonl")
    pairs = contact_pairs(raw)
    rows = checked(prev,"public.jsonl","inputs.seal.json")
    pts = checked(prev,"regions.jsonl","pose.seal.json")
    assert [r["id"] for r in rows]==[r["id"] for r in pts]
    examples = list(mirror(prev,rows,pts))
    strict = sorted(dual(raw),key=lambda item:raw[item[0]]["sha256"])
    public,labels,hands,objects,size = [],[],[],[],[]
    def add(path,sha,question,points,side,source):
        assert digest(Path(path))==sha
        with Image.open(path) as im:
            shape = list(im.size)
        key = hashlib.sha256((sha+"|"+question).encode()).hexdigest()[:24]
        public.append(dict(id=key,image=path,sha=sha,question=question,points=points,size=shape))
        labels.append(dict(id=key,source=source,target=side,pair=sha))
        return shape
    for i,obj in strict:
        r = raw[i]
        pt = [center(r[s+"_box"]) for s in ("left","right")]
        for j,o in enumerate(obj):
            q = "Which hand is in contact with the "+o["name"]+"?"
            dim = add(r["image"],r["sha256"],q,pt,j,"visor")
        assert dim==r["native_size"]
        hands.append(pt)
        objects.append([center(box(o)) for o in obj])
        size.append(dim)
    for i,side,_,_ in examples:
        r = rows[i]
        add(r["image"],r["sha"],r["question"],pts[i]["points"],side,"mirror")
    serialize(out,public,labels)
    ix = pairs.ravel()
    ids = [i for i,_,_,_ in examples]
    v = [i for i,_ in strict]
    assert len(set(raw[i]["sha256"] for i in ix))==len(ix)
    report = dict(matched_names=len({raw[i]["object_name"] for i in ix}),
                  matched_people=len({raw[i]["participant"] for i in ix}),
                  same_person=sum(raw[i]["participant"]==raw[j]["participant"] for i,j in pairs),
                  matched_train=sum(raw[i]["split"]=="train" for i in ix),
                  strict_people=len({raw[i]["participant"] for i in v}),
                  strict_sequences=len({raw[i]["subsequence"] for i in v}),
                  overlap=len(set(v)&set(ix)),mirror_flow=dict(examples[-1][3]),
                  geometry=geometry(np.array(hands),np.array(objects),np.array(size)))
    truth = targets(rows,DATA)[ids]
    action = np.array([side for _,side,_,_ in examples])
    body = np.array([("left","right").index(z) for _,_,z,_ in examples])
    report["history_answer_match"] = int(sum(body==truth))
    report["reverse_screen_hits"] = int(sum(1-action==truth))
    evidence = dict(visor=ix,mirror=ids,strict=v,action=action)
    for m in ("q8","q4"):
        vr,valid,_,_,vs = read_scores(vis,prev/(m+"_vis"),True)
        assert [a["id"] for a in vr]==[a["id"] for a in raw] and valid.all()
        assert all(a["object"]==b["object_name"] and a["sha"]==b["sha256"] for a,b in zip(vr,raw))
        assert all(vr[i]["object"]==vr[j]["object"] for i,j in pairs)
        _,use,_,words,ms = read_scores(prev,prev/m)
        assert use[ids].all()
        vscore = vs[ix,0,:]
        outcome = paired(vscore,np.tile([0,1],len(pairs)))
        outcome["wrong_image"] = metrics(vscore.reshape(-1,2,2)[:,::-1].reshape(-1,2),
                                          np.tile([0,1],len(pairs)))
        outcome["by_name"] = {}
        for key in sorted({raw[i]["object_name"] for i in ix}):
            chosen = np.array([raw[i]["object_name"]==key for i in ix])
            outcome["by_name"][key] = paired(vscore[chosen],np.tile([0,1],chosen.sum()//2))
        mscore = ms[ids,0,:]
        mside = ms[ids,1,:]
        words_ok = (words[ids]>0)==truth[:,None]
        report[m] = dict(same_word=outcome,
                         dual_old_single=metrics(vs[v,0,:],np.array([int(raw[i]["contact_side"]=="right") for i in v])),
                         action=metrics(mscore,action),identity=metrics(mside,action^body),
                         word_hits=words_ok.sum(0).tolist(),
                         two_step=int(np.sum(((mscore.mean(1)>0)^(mside.mean(1)>0))==truth)))
        for name,array in [("match",vscore),("action",mscore),("identity",mside),("word",words_ok)]:
            evidence[m+"_"+name] = array
    np.savez(out/"replay.npz",**evidence)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    a.output.mkdir()
    scores = prepare(a.previous,a.output)
    dump(a.output/"metrics.json",scores)
    for k in ("q8","q4"):
        del scores[k]["same_word"]["by_name"]
    print(json.dumps(scores))
