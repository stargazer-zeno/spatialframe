"""VISOR contact selection. Run python -B -I scripts/mq8_contacts.py RAW OUT [--offline].
Use only under EPIC-KITCHENS VISOR CC BY-NC 4.0 terms (see report).
Inputs are pinned upstream annotations and at most ten original JPEGs per video.
Outputs are a private evidence index, source hashes and inclusion counts only.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time
from urllib.request import Request, urlopen

import PIL
from PIL import Image

ROOT = RAW = None
REV = 'fab59542e7816b1be96699ebfdd405bc299064f1'
KEY = '2v6cgv1x04ol22qp9rm9x2j6a7'
URL = 'https://huggingface.co/datasets/hk239/VISOR/resolve/'+REV+'/'+KEY+'/GroundTruth-SparseAnnotations/'
FILES = {'train': ['P01_03','P06_110','P17_01','P04_12','P14_05'],
         'val': ['P03_22','P07_103','P09_106','P26_01','P29_04']}
LIMIT = 10
OFFLINE = '--offline' in sys.argv
os.umask(0o077)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source(rel):
    if not re.fullmatch(r'(annotations|rgb_frames)/(train|val)/[A-Za-z0-9_/]+\.(json|jpg)', rel):
        raise ValueError('unexpected source path')
    path = RAW/rel
    if not path.resolve().is_relative_to(RAW.resolve()) or path.is_symlink():
        raise RuntimeError('unsafe path')
    if not path.exists():
        if OFFLINE:
            raise FileNotFoundError(rel)
        path.parent.mkdir(exist_ok=True, parents=True)
        for i in range(4):
            try:
                with urlopen(Request(URL+rel,headers={'Accept-Encoding':'identity'}),timeout=15) as f:
                    if f.status!=200: raise ValueError('expected HTTP 200')
                    data=f.read(5_000_001)
                    if not data or len(data)>5_000_000 or int(f.headers.get('Content-Length',len(data)))!=len(data):
                        raise ValueError('wrong length')
                if rel.endswith('.json'):
                    assert type(json.loads(data)['video_annotations']) is list
                else:
                    with Image.open(io.BytesIO(data)) as im:
                        assert im.format=='JPEG'
                        im.load()
                break
            except Exception as exc:
                print('retry',i+1,rel,type(exc).__name__,getattr(exc,'code',None),flush=True)
                if i==3: raise
                time.sleep(1+i)
        with path.open('xb') as out:
            out.write(data)
        path.chmod(0o400)
        if path.read_bytes()!=data: raise IOError('readback mismatch')
    data=path.read_bytes()
    rec=dict(relative_path=rel,bytes=len(data),sha256=digest(data))
    print('verified',rel,len(data),rec['sha256'],flush=True)
    return rec


def annotations():
    paths=['annotations/'+s+'/'+v+'.json' for s,vs in FILES.items() for v in vs]
    with ThreadPoolExecutor(5) as pool:
        return list(pool.map(source,paths))

# VISOR sparse coordinates are defined in the original 1920 x 1080 frame.
# Read the RGB dimensions rather than assuming that the downloaded JPEG is full size.
W,H=1920,1080
SIDES=('left','right')


def box(annotation):
    pts=[p for poly in annotation.get('segments',[]) if len(poly)>=3 for p in poly]
    if not pts:
        return None
    if any(not math.isfinite(x) or not math.isfinite(y) or not (-.01*W<=x<=1.01*W and -.01*H<=y<=1.01*H) for x,y in pts):
        raise ValueError('unexpected VISOR coordinates')
    x,y=zip(*pts)
    b=[max(0.,min(x)),max(0.,min(y)),min(float(W),max(x)),min(float(H),max(y))]
    return b if b[0]<b[2] and b[1]<b[3] else None


def choose(frame):
    entities=frame['annotations']
    by_id={ent['id']:ent for ent in entities}
    if len(entities)!=len(by_id):
        return 'duplicate_mask_ids',None
    hands={}
    for i,side in enumerate(SIDES):
        selected=[e for e in entities if e.get('name')==side+' hand']
        if len(selected)!=1 or not box(selected[0]):
            return 'missing_or_ambiguous_hand',None
        hand=selected[0]
        if hand['class_id']!=300+i:
            raise ValueError('hand name and class disagree')
        hands[side]=hand
    if hands['left']['id']==hands['right']['id'] or hands['left']['segments']==hands['right']['segments']:
        return 'duplicate_hand',None
    contacts={k:e.get('in_contact_object') for k,e in hands.items()}
    if any(t not in by_id and t!='hand-not-in-contact' for t in contacts.values()):
        return 'unknown_contact',None
    if not any(t in by_id for t in contacts.values()):
        return 'neither_in_contact',None
    if contacts['left']==contacts['right']:
        return 'shared_contact',None
    names=Counter(e['name'].strip().casefold() for e in entities)
    candidates=[]
    for side,objid in contacts.items():
        if objid not in by_id:
            continue
        obj=by_id[objid]
        name=obj['name'].strip().casefold()
        if not name or name in {'unknown','other','hand','left hand','right hand','left glove','right glove','glove'} or not box(obj):
            continue
        candidates.append((names[name],objid,side))
    if not candidates:
        return 'no_identifiable_object',None
    # Entity id breaks ties between equally specific targets. No hand order, side or x coordinate.
    count,oid,side=min(candidates)
    obj=by_id[oid]
    return 'eligible',dict(contact_side=side, object_name=obj['name'],
        object_class_id=obj['class_id'], object_name_instances=count, object_exhaustive=obj.get('exhaustive'),
        object_candidates=len(candidates),status='explicit_contact',mask_ids={**{s:v['id'] for s,v in hands.items()},'object':oid},
        native_boxes={**{s:box(v) for s,v in hands.items()},'object':box(obj)})


def select(ann):
    source_path=ann['relative_path']
    split=source_path.split('/')[1]
    vid=Path(source_path).stem
    person=vid.split('_')[0]
    d=json.loads((RAW/source_path).read_bytes())
    counts=Counter()
    selected=[]
    for i,frame in enumerate(d['video_annotations']):
        im=frame['image']
        status,pick=choose(frame)
        counts[status]+=1
        if pick is None or len(selected)>=LIMIT:
            continue
        if not (im['video']==vid and re.fullmatch(re.escape(vid)+r'_frame_[0-9]+\.jpg',im['name'])
                and im['image_path']==vid+'/'+im['name']):
            raise ValueError('unexpected image')
        rel='rgb_frames/'+split+'/'+person+'/'+im['image_path']
        selected.append(dict(id=im['name'][:-4],split=split,video=vid,participant=person,
                           subsequence=im['subsequence'],annotation_file=str(RAW/source_path),
                           annotation_sha256=ann['sha256'], frame_index=i, source_image=rel,**pick))
    return selected,dict(split=split,video=vid,participant=person,total=sum(counts.values()),
                          selected=len(selected),screen=dict(counts))


def plan():
    anns=annotations()
    rows,videos=[],[]
    for rec in anns:
        selections,video=select(rec)
        rows.extend(selections)
        videos.append(video)
        print(json.dumps(video,sort_keys=True),flush=True)
    assert len(set(r['id'] for r in rows))==len(rows)
    assert len(set(v['participant'] for v in videos))==len(videos)==10
    return anns,rows,videos


def retrieve(plan_rows):
    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(source,[r['source_image'] for r in plan_rows]))

def as_line(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n'


def as_file(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+'\n'


def seal(name,body):
    dst=ROOT/name
    if not dst.exists():
        with dst.open('x') as out:
            out.write(body)
    if dst.read_bytes()!=body.encode():
        raise RuntimeError('different frozen output '+name)
    print('sealed',name,digest(body.encode()))
    return digest(body.encode())


def enrich(sel,record):
    assert sel['source_image']==record['relative_path']
    path=RAW/sel['source_image']
    assert digest(path.read_bytes())==record['sha256']
    with Image.open(path) as im:
        assert im.format=='JPEG' and im.mode=='RGB'
        w,h=im.size
        assert w>0 and h>0 and abs(w/h-W/H)<.012
        im.load()
    frame=json.loads(Path(sel['annotation_file']).read_bytes())['video_annotations'][sel['frame_index']]
    ids=sel['mask_ids']
    lookup={a['id']:a for a in frame['annotations']}
    assert frame['image']['name']==path.name
    assert len(set(ids.values()))==3
    assert lookup[ids[sel['contact_side']]]['in_contact_object']==ids['object']
    assert lookup[ids['object']]['name']==sel['object_name']
    boxes={}
    clipped=[]
    for key,aid in ids.items():
        a=lookup[aid]
        if key in SIDES:
            assert key+' hand'==a['name']
            assert (a['in_contact_object']==ids['object'])==(key==sel['contact_side'])
        if any(not(0<=x<=W and 0<=y<=H) for p in a['segments'] for x,y in p):
            clipped.append(key)
        x0,y0,x1,y1=sel['native_boxes'][key]
        v=[x0*w/W,y0*h/H,x1*w/W,y1*h/H]
        assert 0<=v[0]<v[2]<=w and 0<=v[1]<v[3]<=h
        boxes[key+'_box']=v
    assert boxes['left_box']!=boxes['right_box']
    return dict(**sel,**boxes,image=str(path),sha256=record['sha256'],width=w,height=h,
        xyxy_units='RGB pixel edges',native_size=[W,H],clipped_masks=clipped,
        local_human_review=False)


def main():
    global ROOT, RAW
    if len(sys.argv) not in (3,4) or sys.argv[3:] not in ([],['--offline']):
        raise SystemExit('usage: python -B -I scripts/mq8_contacts.py RAW OUT [--offline]')
    RAW,ROOT=map(lambda p:Path(p).resolve(),sys.argv[1:3])
    ROOT.mkdir(parents=True,exist_ok=True)
    anns,rows,videos=plan()
    images=retrieve(rows)
    frames=[enrich(s,im) for s,im in zip(rows,images)]
    assert len(frames)==len(rows)==sum(v['selected'] for v in videos)
    assert all(v['selected']==min(LIMIT,v['screen'].get('eligible',0)) for v in videos)
    assert len({r['sha256'] for r in frames})==len(frames)
    assert all(len({r['image'] for r in frames if r['video']==v['video']})==v['selected'] for v in videos)
    totals={}
    for group in ['train','val','all']:
        vs=[v for v in videos if group in (v['split'],'all')]
        fs=[f for f in frames if group in (f['split'],'all')]
        counts=sum((Counter(v['screen']) for v in vs),Counter())
        totals[group]=dict(total=sum(v['total'] for v in vs), videos=len(vs), selected=len(fs),
            screen=dict(counts), eligible_skipped_by_cap=counts['eligible']-len(fs),
            contact_sides=dict(Counter(r['contact_side'] for r in fs)),
            rgb_sizes=dict(Counter(str(r['width'])+'x'+str(r['height']) for r in fs)),
            target_unique_name=sum(r['object_name_instances']==1 for r in fs),
            target_exhaustive=dict(Counter(str(r['object_exhaustive']) for r in fs)),
            distinct_physical_candidates=dict(Counter(str(r['object_candidates']) for r in fs)),
            frames_with_clipped_boxes=sum(bool(r['clipped_masks']) for r in fs),
            hand_order_reversed=sum((r['left_box'][0]+r['left_box'][2])>(r['right_box'][0]+r['right_box'][2]) for r in fs))
    source_info=dict(source_doi='10.5523/bris.2v6cgv1x04ol22qp9rm9x2j6a7',
        mirror_base=URL,revision=REV,raw_root=str(RAW),files=anns+images,
        annotations_bytes=sum(a['bytes'] for a in anns),rgb_bytes=sum(a['bytes'] for a in images),
        license='CC BY-NC 4.0',license_url='https://creativecommons.org/licenses/by-nc/4.0/')
    source_hash=seal('sources.json',as_file(source_info))
    rows_hash=seal('frames.jsonl',''.join(as_line(r) for r in frames))
    summary=dict(protocol=dict(max_per_video=LIMIT,order='source order',seed=None,videos=FILES,
            native_width=W,native_height=H,strict_contacts=True,allow_fallback=False),
            totals=totals,by_video=videos,sources_sha256=source_hash,frames_sha256=rows_hash,
            script_sha256=digest(Path(__file__).read_bytes()),python=platform.python_version(),
            pillow=PIL.__version__,new_human_reviews=0,model_inference=False)
    seal('summary.json',as_file(summary))
    print(as_file(totals))


if __name__=='__main__':
    main()
