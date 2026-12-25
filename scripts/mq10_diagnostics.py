"""Check paired decisions and count source-mask pixels inside sealed P0 crops.

Run python scripts/mq10_diagnostics.py PREVIOUS P0_RUN OUTPUT from the repo root.
P0_RUN contains sample/ and crops/. Writes aggregate JSON only. No new inference.
"""
import argparse
from collections import defaultdict, Counter
from pathlib import Path
import json
import numpy as np
from mq10_evidence import dual
from mq10_crops import verified
from mq8_read import read_scores, targets
from mq8_data import DATA, checked, digest, dump, read


def metrics(a,b,act,left):
    # Examine both orderings of the same physical candidate pair, separately.
    va = (a*(2*act[:,None]-1)>0).all(1)
    vb = (b*(2*left[:,None]-1)>0).all(1)
    x = np.array([va & vb,va & ~vb,~va & vb,~va & ~vb]).sum(1)
    assert x.sum()==len(a)
    return dict(n=len(a),action=int(va.sum()),identity=int(vb.sum()),
                both=int(x[0]),action_only=int(x[1]),identity_only=int(x[2]),neither=int(x[3]),
                act_switch=int((a.prod(1)<0).sum()),id_switch=int((b.prod(1)<0).sum()),
                right_candidate_act=int(act.sum()),right_candidate_id=int(left.sum()),
                same_choice_both_colors=int((((a>0)==(b>0)).all(1)).sum()))


def same_target(prev,sample):
    expected = json.loads((sample/"metrics.json").read_bytes())
    frame = read(prev/"visor"/"frames.jsonl")
    assert digest(prev/"visor"/"frames.jsonl")==json.loads((prev/"visor"/"inputs.seal.json").read_bytes())["source"]
    anon = checked(sample,"public.jsonl","seal.json")
    gt = checked(sample,"labels.jsonl","seal.json")
    assert [v["id"] for v in anon]==[z["id"] for z in gt]
    action = {v["sha"]:z["target"] for v,z in zip(anon,gt) if z["source"]=="mirror"}
    result = {}
    with np.load(sample/"replay.npz",allow_pickle=False) as cache:
        for m in ["q8","q4"]:
            r,use,_,_,scores = read_scores(prev,prev/m)
            idx = cache["mirror"]
            assert use[idx].all()
            qa = targets(r,DATA)[idx]
            assert all([x[2:].strip() for x in v["options"]]==["Left","Right"] for v in r)
            act = np.array([action[r[i]["sha"]] for i in idx])
            assert np.array_equal(act,cache["action"])
            assert expected["history_answer_match"]==len(idx)==len(action)
            by = result[m] = {}
            ds = [("mirror",scores[idx],act,act^qa)]
            vr,vu,_,_,vs = read_scores(prev/"visor",prev/(m+"_vis"),True)
            ids = np.union1d(cache["visor"],cache["strict"])
            assert len(ids)==33 and vu[ids].all()
            assert all(frame[i]["id"]==vr[i]["id"] and
                       sum(frame[i]["left_box"][::2])<sum(frame[i]["right_box"][::2]) for i in ids)
            vc = np.array([int(frame[i]["contact_side"]=="right") for i in ids])
            ds.append(("visor",vs[ids],vc,np.zeros_like(vc)))
            for source,s,a,l in ds:
                by[source] = {}
                for name,mask in [("all",a>=0),("same",a==l),("different",a!=l)]:
                    by[source][name]=metrics(s[mask,0],s[mask,1],a[mask],l[mask])
            assert by["mirror"]["all"]["action"]==expected[m]["action"]["both"]
            assert by["mirror"]["all"]["identity"]==expected[m]["identity"]["both"]
    return result


def raster(entries,wh):
    from PIL import Image, ImageDraw
    m=Image.new("1",wh)
    d=ImageDraw.Draw(m)
    for e in entries:
        for poly in e["segments"]:
            if len(poly)>=3:
                d.polygon([(round(x),round(y)) for x,y in poly],fill=1)
    return np.asarray(m)

def windows(mask,boxes):
    return np.array([int(mask[y:v,x:u].sum()) for x,y,u,v in boxes])


def visibility(p,r):
    rows,jobs = verified(r/'sample',r/'crops')
    gt = {t['id']:t for t in checked(r/'sample','labels.jsonl','seal.json')}
    fs = read(p/'visor/frames.jsonl')
    sel = {fs[i]['sha256']:fs[i] for i,_ in dual(fs)}
    output={}
    byid={row["id"]:row for row in rows}
    for mode in ['hands','neighbor','wrong']:
        answers=defaultdict(list)
        count=Counter()
        for j in jobs:
            t=gt[j["id"]]
            if t['source']!="visor" or j['order'] or j['condition']!=mode:
                continue
            f=sel[j["sha"]]
            ann=Path(f["annotation_file"])
            assert digest(ann)==f["annotation_sha256"]
            a=json.loads(ann.read_bytes())["video_annotations"][f['frame_index']]['annotations']
            source=byid[j["id"]]
            assert source["sha"]==t["pair"]
            target=t['target']
            wh=tuple(f["native_size"])
            hd=next(e for e in a if e["id"]==f['mask_ids'][['left','right'][target]])
            hand=windows(raster([hd],wh),j["boxes"])
            objs=[e for e in a if "Which hand is in contact with the "+e["name"]+"?"==source["question"]]
            if mode!="wrong":
                assert len(objs)==1 and objs[0]['id']==hd["in_contact_object"]
            obj=windows(raster(objs,wh),j["boxes"])
            count['own_hand_pixels_present']+=int(hand[target]>0)
            count['own_window_object']+=int(obj[target]>0)
            count['either_window_object']+=int(obj.max()>0)
            count['tie']+=int(obj[target]==obj[1-target])
            hit=int(obj[target]>obj[1-target])
            count['correct']+=hit
            answers[t["pair"]].append(hit)
        assert len(answers)==15 and all(len(a)==2 for a in answers.values())
        output[mode]=dict(count,pairs=sum(min(x) for x in answers.values()))
    return output


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("previous","run","output"):
        p.add_argument(key,type=Path)
    x = p.parse_args()
    metrics = same_target(x.previous,x.run/"sample")
    vis = visibility(x.previous,x.run)
    dump(x.output,dict(same_target=metrics,visibility=vis))
    print("matched and visibility diagnostics saved",x.output)
