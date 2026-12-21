"""Audit AV2 source separation and freeze compact, development-only diagnostics.

Run CACHE RUN COCO_PILOT_RUN NEW_REPORT after prediction seal and review forms.
Private reserved records are checksummed only. No oracle enters the predictor.
"""
from collections import Counter, defaultdict
from importlib.metadata import version
from itertools import combinations
import math
from pathlib import Path
import sys
import numpy as np

from mirrorframe.av2_input_v4 import parse, right_score, solve
from v4_av2_frames import lines, nearby, screen
from v4_av2_packet import DEV
from v4_av2_project import rot, QUAT, XYZ, vec
from v4_av2_sources import SEED
from v4_s1_dev import paired_power
from v4_s1_history import digest
from v4_s1_packet import read,save
from v4_s1_verify import require,filehash,review_check

METHODS=('screen','heading','height','ground','ray_height')


def audit(cache,run,co):
    folder=run/'cohort'
    seal=read(folder/'manifest.json')
    for parent,name in [(run,'inputs'),(folder,'files')]:
        for k,h in seal[name].items():
            require(filehash(parent/k)==h,'changed '+k)
    require(not seal['evidence_verified'] and not seal['actual_human_reviews'],'wrong evidence')
    frames=read(run/'frames.json')
    pool=read(run/'pool.json')
    index={r['key']:r for r in frames}
    logs=read(run/'log_queue.json')
    require(len(set(logs))==len(logs)==850 and all('/test/' not in k for k in logs),'log order')
    require(not any(nearby(a,b) for a,b in combinations(frames,2)),'time or position repeated')
    selected,rejections=screen(frames,read(co/'history.json'),lines(co/'inventory.jsonl'))
    require(selected==pool['selected'] and rejections==pool['rejected'],'dedup')
    accepted=set(sum(selected.values(),[]))
    hashes=set()
    pages={}
    used=[]
    for name,n in [('dev',60),('reserved',300)]:
        sources=read(folder/f'{name}.sources.json')
        rows=read(folder/f'{name}.public.json')
        keys={s['key'] for s in sources.values()}
        expected=[k for k in logs if k in accepted and (index[k]['city'] in DEV)==(name=='dev')][:n]
        require(len(keys)==len(sources)==n and keys==set(expected),'invalid membership')
        require(not (hashes & set(sources)),'photo overlap')
        hashes.update(sources)
        require(Counter(r['image_sha256'] for r in rows)==Counter({k:4 for k in sources}),'bad groups')
        for r in rows:
            require(set(r)=={'id','image_sha256','question','options'} and
                    digest((r['image_sha256']+'|'+r['question']).encode())==r['id'] and
                    r['options']==['left','right'] and parse(r['question']) is not None,'schema')
        draws=read(folder/f'{name}.review.json')
        review_check(rows,draws)
        page=run/f'review-{name}'
        status=read(page/'status.json')
        require(status['pending']==[b['sample'] for b in draws] and not status['reviewed'],'bad draws')
        pages[name]=filehash(page/(name+'.html'))
        for sha,s in sources.items():
            r=index[s['key']]
            photo=cache/'photos'/(Path(s['key']).name+'.jpg')
            require(s['raw_sha256']==r['sha']==filehash(photo) and filehash(folder/'marked'/(sha+'.png'))==sha,
                    'bad input')
            require(s['path']==r['path'] and s['path'].startswith(s['key']),'invalid photo key')
            used.append(abs(r['candidate']['stamp']-r['aligned']['timestamp']))
    require(max(used)<=26_000_000,'timestamp mismatch')
    return dict(total=pool['total'],viable=pool['viable'],spaced=pool['spaced'],
        rejected=pool['rejected'],usable=len(accepted),photos=len(hashes),max_offset_ns=max(used),
        city_pool=dict(Counter(index[k]['city'] for k in accepted)),pages=pages)


def cluster_ci(d,sites):
    # Resample entire connected components. Weight images equally within a draw.
    _,ix=np.unique(sites,return_inverse=True)
    n=np.bincount(ix)
    gains=np.bincount(ix,weights=d)
    draw=np.random.default_rng(SEED).integers(len(n),size=(10000,len(n)))
    boot=gains[draw].sum(axis=1)/n[draw].sum(axis=1)
    return np.quantile(boot,[.025,.975]).tolist()


def locate(box,projections,expected):
    # Diagnostic only. This compares visible detector boxes with projected
    # amodal rectangles. It cannot establish identity behind an occluder.
    p=np.array(projections)
    a=np.array(box)
    wh=np.maximum(0,np.minimum(p[:,2:],a[2:])-np.maximum(p[:,:2],a[:2]))
    common=wh.prod(axis=1)
    union=(p[:,2:]-p[:,:2]).prod(axis=1)+(a[2:]-a[:2]).prod()-common
    iou=common/union
    return bool(iou[expected]>=.3 and iou.argmax()==expected)


def compare(a,b,sites=None):
    d=np.array(a,dtype=int)-np.array(b,dtype=int)
    rate=float(np.mean(abs(d)))
    rng=np.random.default_rng(SEED)
    interval=np.quantile(rng.choice(d,size=(10000,len(d))).mean(axis=1),[.025,.975])
    return dict(gain=int(sum(d>0)),harm=int(sum(d<0)),n=len(d),delta=float(d.mean()),ci=interval.tolist(),
                site_ci=cluster_ci(d,sites) if sites else None,
                discordance=rate,n_for_5pp=paired_power(rate) if rate>=.05 else None)


def summarize(truth,pred,overlaps,site_map=None):
    methods={}
    events={}
    for m in METHODS:
        groups=defaultdict(dict)
        slices=defaultdict(list)
        for t in truth:
            p=pred[t['id']]
            v=p['pred'][m] if p else None
            slices['all'].append(v==t['answer'])
            slices['driver' if t['body'] else 'screen'].append(v==t['answer'])
            groups[t['group']][t['kind']]=(v,t['answer'])
        pairs=defaultdict(Counter)
        outcomes=[]
        for sha,g in groups.items():
            x,y=g['base']
            for k,(p,label) in g.items():
                if k=='base':
                    continue
                both=x==y and p==label
                c=pairs[k]
                c['n']+=1
                c['answer_changed']+=int(y!=label)
                c['transition_correct']+=int(None not in (p,x) and (p!=x)==(label!=y))
                c['both']+=int(both)
                if k=='frame':
                    outcomes.append(both)
                    slices['overlap_pair' if overlaps[sha] else 'clear_pair'].append(both)
        events[m]=outcomes
        methods[m]=dict(slices={k:[sum(v),len(v)] for k,v in slices.items()},pairs=dict(pairs))
    sites=[site_map[k] for k in groups] if site_map else None
    return dict(methods=methods,ray_height_vs={m:compare(events['ray_height'],events[m],sites) for m in METHODS[:-1]})


def diagnostic(run):
    folder=run/'cohort'
    dev=run/'dev'
    frozen=read(dev/'manifest.json')
    require(frozen['input']==filehash(folder/'dev.public.json'),'input not frozen')
    for k,sha in frozen['files'].items():
        require(filehash(dev/k)==sha,k)
    rows=read(folder/'dev.public.json')
    observations=read(dev/'observations.json')
    results=read(dev/'predictions.json')
    require(len(observations)==60 and len(results)==240,'wrong scope')
    for r in rows:
        recomputed=solve(parse(r['question']),observations[r['image_sha256']],r['options'])
        require(recomputed==results[r['id']],'decision mismatch')
    truth=read(folder/'dev.private.json')
    sources=read(folder/'dev.sources.json')
    keys={s['key'] for s in sources.values()}
    records={r['key']:r for r in read(run/'frames.json') if r['key'] in keys}
    overlap={}
    oracle=Counter()
    modes=Counter()
    angles=[]
    binding=Counter()
    valid={}
    for sha,s in sources.items():
        row=records[s['key']]
        overlap[sha]=max(row['candidate']['overlap'])>=.10
        a=row['aligned']
        o=observations[sha]
        good={}
        for idx,name in enumerate(s['names']):
            k=o['match'][name] if o else None
            good[name]=k is not None and locate(o['dets'][k]['box'],a['boxes'],idx)
            binding['assigned']+=int(k is not None)
            binding['box_match']+=int(good[name])
            binding['total']+=1
        valid[sha]=good
        binding['viewer_match']+=int(good[s['names'][0]])
        binding['all_three']+=int(all(good.values()))
        forward=a['camera_forward']
        gt=math.atan2(-forward[0],-forward[2])
        if o and o['yaw'] is not None:
            ray=math.atan2(o['rings'][s['names'][0]][0]-o['size'][0]/2,.85*o['size'][0])
            angles.append(abs(math.degrees(math.remainder(o['yaw']+ray-gt,2*math.pi))))
    for t,r in zip(truth,rows,strict=True):
        sha=t['group']
        source=sources[sha]
        a=records[source['key']]['aligned']
        j=source['names'].index(t['target'])
        v=a['vehicles'][0]
        target=a['vehicles'][j]
        q=parse(r['question'])
        require(t['id']==r['id'] and r['image_sha256']==sha and q.viewer==t['viewer']==source['names'][0]
                and q.target==t['target'] and q.body==t['body'] and j!=0 and not t['evidence_verified']
                and t['viewer_track']==v['track_uuid'] and t['target_track']==target['track_uuid'],'bad identity')
        lateral=float((vec(target,XYZ)-vec(v,XYZ))@rot(vec(v,QUAT))[:,1])
        require(abs(lateral-a['lateral'][j-1])<1e-6 and
                t['answer']==int(lateral<0 if q.body else a['uv'][j][0]>a['uv'][0][0]),'sign mismatch')
        if not t['body']:
            continue
        o=observations[sha]
        p=results[t['id']]
        modes[p['mode'] if p else 'no_markers']+=1
        ok=valid[sha][q.viewer] and valid[sha][q.target]
        stratum='matched' if ok else 'other'
        binding[stratum+'_driver']+=1
        binding[stratum+'_correct']+=int(p is not None and p['pred']['ray_height']==t['answer'])
        if not o or p['mode']!='both':
            continue
        pos=np.asarray(a['camera_xyz'])[:,[0,2]]
        f=a['camera_forward']
        gt=math.atan2(-f[0],-f[2])
        ray=math.atan2(o['rings'][q.viewer][0]-o['size'][0]/2,.85*o['size'][0])
        fixed=solve(q,dict(o,yaw=gt-ray),r['options'])
        oracle['n']+=1
        oracle['observed']+=int(p['pred']['ray_height']==t['answer'])
        oracle['heading_only_fixed']+=int(fixed['pred']['ray_height']==t['answer'])
        oracle['displacement_only_fixed']+=int((right_score(pos[0],pos[j],o['yaw']+ray)>0)==t['answer'])
        oracle['both_fixed']+=int((right_score(pos[0],pos[j],gt)>0)==t['answer'])
    require(len(truth)==240,'incomplete dev')
    sites=read(run/'site_clusters.json')['memberships']['dev']
    require(set(sites)==set(sources),'site index mismatch')
    return dict(**summarize(truth,results,overlap,sites),driver_modes=dict(modes),privileged_driver=dict(oracle),
                detection_proxy=dict(binding),
                heading_count=len(angles),median_angle_error=float(np.median(angles)) if angles else None,
                angle_error_gt90=sum(x>90 for x in angles),evidence_verified=False)


def verify(cache,run,co,report):
    status=audit(cache,run,co)
    status['site_clusters']=read(run/'site_clusters.json')['summary']
    status['sites_sha256']=filehash(run/'site_clusters.json')
    scores=diagnostic(run)
    report.mkdir(parents=True)
    save(report/'dev.json',scores)
    for name,src in [('manifest.json','cohort/manifest.json'),('predictions.json','dev/manifest.json'),
                     ('pilot-protocol.md','pilot-protocol.md')]:
        (report/name).write_bytes((run/src).read_bytes())
    paths=[*sorted(Path('scripts').glob('v4_av2_*.py')),Path('src/mirrorframe/av2_input_v4.py')]
    save(report/'audit.json',dict(run=run.name,history=co.name,source=status,
        code={str(p):filehash(p) for p in paths},files={p.name:filehash(p) for p in report.iterdir()},
        python=sys.version.split()[0],packages={k:version(k) for k in
        ['torch','numpy','Pillow','pyarrow','transformers','requests']},evidence_verified=False))
    print(status,scores)


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
