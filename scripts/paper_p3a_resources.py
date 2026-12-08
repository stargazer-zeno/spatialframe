"""Account for cached hybrid tool cost for P3a scoring, independently of routing.

The scorer calls dev_cost then projected_cost. Inputs are frozen P1 stage times,
reader seals and archived provider receipts. Output is raw seconds, incremental
seconds, requests and reported tokens per possible action, with imputation flags.
"""
from pathlib import Path
import numpy as np
from paper_p1_evidence import digest,read,joint
from paper_p1_direct import INPUT
from paper_p1_routes import limb_part


def stratum(item):
    return len(item['options']),bool(limb_part(item['question'],len(item['options'])))


def estimate(values,items,query):
    keys=[stratum(r) for r in items]
    result=[]
    for q in query:
        key=stratum(q)
        pool=[v for k,v in zip(keys,values) if v is not None and k==key]
        if not pool:pool=[v for v in values if v is not None]
        result.append(float(np.mean(pool)))
    return result


def dev_cost(p1,seed):
    inputs=read(INPUT/'dev.json');folder=p1/'reader_latency'/str(seed)
    seals=read(folder/'seal.json')
    table=Path('reports/paper_p1_baselines')
    manifest=read(table/'manifest.json')['files']
    for name in ('dev_tool_latency.json','dev_pipeline_latency.json'):
        assert digest(table/name)==manifest[name]
    tool=read(table/'dev_tool_latency.json')[str(seed)]['rows']
    pipe=read(table/'dev_pipeline_latency.json')[str(seed)]['rows']
    pose={v['id']:v for v in read(joint.DEV_PUBLIC/'public_evidence.json')}
    data=[];fields=('raw','tool','reader','api','tokens')
    for it,t,total in zip(inputs,tool,pipe,strict=True):
        k=it['id'];path=folder/'rows'/(k+'.json')
        assert k==t['id']==total['id'] and digest(path)==seals[path.name]
        profile=read(path);raw=profile['raw'];marked=profile['marked']['hybrid']
        assert abs(raw+marked+t['hybrid']-total['hybrid'])<1e-7
        base=Path(it['tool_record']).parents[1]
        stages=[];requests=tokens=missing=0
        candidate=base/'human_candidates'/(k+'.json')
        if it['route']=='limb_v3' and candidate.exists():stages.append(read(candidate)['record']['seconds'])
        files=list((base/'items'/k).glob('*.json'))
        paw=pose.get(k,{})
        if paw.get('pose_receipt_sha256'):
            path=joint.DEV_PUBLIC/'items'/it['image_sha256']/'blind_pose.json'
            assert digest(path)==paw['pose_receipt_sha256']
            files.append(path)
        for f in files:
            rec=read(f)
            if 'http_status' not in rec or 'seconds' not in rec:continue
            stages.append(rec['seconds'])
            attempts=sorted((f.parent/(f.stem+'_attempts')).glob('*.json'))
            # Some collectors preserve per-attempt receipts, others only their final request.
            replies=[a for a in (read(p) for p in attempts) if isinstance(a,dict) and 'http_status' in a] or [rec]
            for a in replies:
                usage=(a.get('raw') or {}).get('usage') or {}
                requests+=1;tokens+=usage.get('total_tokens') or 0
                missing+=int(not usage.get('total_tokens'))
        elapsed=sum(stages) if stages else None
        if t['requested']:
            assert elapsed is not None and abs(elapsed-t['hybrid'])<1e-6
        data.append(dict(raw=raw,tool=elapsed,reader=marked if t['requested'] or not it['observation'] else None,
                         api=requests if stages else None,tokens=tokens if stages else None,
                         unreported=missing,requested=t['requested']))
    for key in fields:
        vals=[r[key] for r in data];est=estimate(vals,inputs,inputs)
        for i,r in enumerate(data):
            r[key+'_estimated']=vals[i] is None
            if vals[i] is None:r[key]=est[i]
    return inputs,data


def projected_cost(items,dev,data):
    estimates={k:estimate([v[k] for v in data],dev,items) for k in ('raw','tool','reader','api','tokens')}
    return [{k:v[i] for k,v in estimates.items()} for i in range(len(items))]
