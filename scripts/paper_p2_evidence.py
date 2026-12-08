"""Build train-only blind Stream A geometry and Stream B crops. Usage: RUN.

Reads frozen public train inputs, machine tool receipts and seed-specific Init
predictions. Writes a sealed public bank, with no scoring or answer-file access.
"""
from pathlib import Path
import math
import sys
import numpy as np
from PIL import Image
from native_chain_scores import SEEDS
from native_human_pose_policy import PARTS
from paper_p1_ablate import aligned,gate,text_body
from paper_p1_direct import HIST,digest,save
from paper_p1_evidence import joint,read
from paper_p1_routes import limb_part

JOINT=HIST/'native_joint_evidence_20261124T175017Z_pengxingchen-91'


def zoom(box):
    if not box:
        return None
    x,y,X,Y=box
    dx,dy=.35*(X-x),.35*(Y-y)
    return [max(0,x-dx),max(0,y-dy),min(1,X+dx),min(1,Y+dy)]


def normalized(box,scale):
    if not box or len(box)!=4:
        return None
    b=[min(1.,max(0.,float(v)/scale[j%2])) for j,v in enumerate(box)]
    return b if b[2]>b[0] and b[3]>b[1] else None


def geometry(item,paw):
    path=Path(item['tool_record'])
    assert digest(path)==item['tool_record_sha256']
    with Image.open(item['image']) as im: w,h=im.size
    obs=read(path)['observation']
    tool=obs.get('tool') or {}
    ob=tool.get('observations') or {}
    box=normalized(ob.get('target_box'),(w,h))
    owner=normalized(ob.get('subject_box'),(w,h))
    source=[item['tool_record_sha256']]
    public_box=normalized((paw or {}).get('target_box'),(1000,1000))
    if public_box: box=public_box
    file=path.parents[1]/'items'/item['id']/'normalized_geometry.json'
    if not box and file.is_file():
        machine=read(file).get('value') or {}
        if machine.get('status')=='ok':
            box=normalized(machine.get('target_box'),(1000,1000))
            owner=normalized(machine.get('owner_box'),(1000,1000))
        source.append(digest(file))
    points={}
    if paw:
        for k,p in paw['paw_centers'].items():
            points[k]=[p[0]/1000,p[1]/1000,1.]
    pose=tool.get('raw_pose') or {}
    joints=PARTS.get(item.get('part') or limb_part(item['question'],len(item['options'])),[])
    for side,name in enumerate(('left','right')):
        for j in joints:
            idx=j+side
            if idx<len(pose.get('scores',[])) and pose['scores'][idx]>=.25:
                px,py=pose['points'][idx][:2]
                points[name+str(j)]=[px/w,py/h,pose['scores'][idx]]
    center=[(box[0]+box[2])/2,(box[1]+box[3])/2] if box else None
    ranks=[]
    if box:
        for name,(x,y,score) in points.items():
            edge=math.hypot(max(box[0]-x,0,x-box[2]),max(box[1]-y,0,y-box[3]))
            ranks.append(dict(name=name,edge=edge,center=math.dist(center,(x,y)),weight=score))
    ranks.sort(key=lambda r:(r['edge'],r['center'],r['name']))
    sides={}
    for name in ('left','right'):
        entries=[r for r in ranks if r['name'].startswith(name)]
        if entries:
            sides[name]=dict(distance=min(r['center'] for r in entries),
                             envelope=max(r['weight']*math.exp(-r['edge']/max(.001,math.dist(box[:2],box[2:]))) for r in entries))
    both=len(sides)==2
    margin=sides['right']['distance']-sides['left']['distance'] if both else None
    support=sides['left']['envelope']-sides['right']['envelope'] if both else None
    orientation=None
    if len(pose.get('scores',[]))>6 and min(pose['scores'][5:7])>=.25:
        orientation=(pose['points'][6][0]-pose['points'][5][0])/w
    gap=ranks[1]['center']-ranks[0]['center'] if len(ranks)>1 and ranks[1]['edge']==ranks[0]['edge'] else (ranks[1]['edge']-ranks[0]['edge'] if len(ranks)>1 else None)
    flags=[]
    if sum(r['edge']==0 for r in ranks)>1:flags.append('multi_limb_overlap')
    if not owner and not paw or owner and center and not(owner[0]<=center[0]<=owner[2] and owner[1]<=center[1]<=owner[3]):flags.append('owner_ambiguous')
    if not box or len(ranks)<2 or gap is None or gap<.02:flags.append('low_confidence')
    return dict(box=box,center=center,crop=zoom(box),sides=sides,distance_margin=margin,
                orientation=orientation,envelope_margin=support,rank=ranks,gap=gap,flags=flags,source=source)


def prepare(run):
    items=joint.public_rows(joint.OLD,'train')
    assert digest(joint.TRAIN_PUBLIC)==joint.joint.TRAIN_SHA
    paws={r['id']:r for r in read(joint.TRAIN_PUBLIC)}
    bank=[]
    for item in items:
        assert digest(Path(item['image']))==item['image_sha256']
        geo=geometry(item,paws.get(item['id']))
        bank.append(dict(id=item['id'],group=item['source_group'],image=item['image'],
            image_sha256=item['image_sha256'],question=item['question'],options=item['options'],
            family='animal'+str(len(item['options'])) if item['category']=='animal' else 'human2',geo=geo))
    save(run/'public_train.json',bank)
    files={'public_train.json':digest(run/'public_train.json')}
    for seed in SEEDS:
        root=JOINT/str(seed)
        parent=root/'train_features.json'
        assert digest(parent)==read(root/'chain_freeze.json')['train_features']
        scores=joint.score_rows(joint.OLD,'train',items,seed)
        rows=[]
        policy=gate.Policy.from_dict(read(joint.OLD/str(seed)/'policy.json'))
        for it,p,prior,record in zip(items,read(parent),scores,bank,strict=True):
            assert it['id']==p['id'] and it['options']==p['options']
            missing=p['side'] is None and p['match'] is None
            fallback=bool(p['request'] and missing)
            raw=[v['direct'] for v in prior]
            marked=[v['marked'] for v in prior]
            preds=[]
            for s in range(len(raw)):
                order=[(s+j)%len(raw) for j in range(len(raw))]
                view=aligned(raw,s)
                idx=gate.public_raw_choice(view,[text_body(it['options'][j]) for j in order])
                visual=gate.predict_one(policy,view,lambda:aligned(marked,s) if it['observation'] else None,raw_choice=idx)
                preds.append(order[visual.pred] if missing else p['agent'])
            assert preds[0]==p['agent'],(it['id'],preds,p['agent'])
            rawfeat=aligned(raw,0).features
            g=record['geo']
            low=rawfeat[0]<.15 or ('low_confidence' in g['flags'] and p['request'])
            rows.append(dict(id=it['id'],init=preds,side=p['side'],match=p['match'],raw_features=rawfeat,
                routed=p['request'],missing=missing,called_fallback=fallback,low=low,
                use=fallback or low or record['family']=='animal4',raw_scores=raw))
        name=f'prior_{seed}.json'
        save(run/name,rows)
        files[name]=digest(run/name)
    save(run/'public_seal.json',files)


if __name__=='__main__': prepare(Path(sys.argv[1]))
