"""Verify and package completed trainee paths, teacher decisions, costs and versioned training manifests.

Usage: audit_native_agent_trajectories.py RUN smoke|full OUTPUT. Reads only
training data, indexed real requests and frozen student logits. Does not train.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
from native_agent_trajectories import DATA, INIT, atom, read, read_jsonl, sha256


def audit(run,stage,out):
    protocol=read(run/'protocol.json')
    assert sha256(INIT/'adapter_model.safetensors')==protocol['init']
    assert sha256(run/'queue.jsonl')==protocol['queue']
    queue={r['id']:r for r in read_jsonl(run/'queue.jsonl')}
    data={name:read_jsonl(run/stage/(name+'.jsonl')) for name in ('ledger','inputs','demos','hard')}
    ids=set(protocol['smoke'] if stage=='smoke' else queue)
    gold={r['id']:r['answer'] for r in read_jsonl(DATA/'train_gold.jsonl')}
    assert set(queue)==set(gold) and len(ids)==(12 if stage=='smoke' else 2247)
    ledger,inputs,demos,hard=[{r['id']:r for r in data[k]} for k in data]
    assert all(len(m)==len(v) for m,v in zip([ledger,inputs,demos,hard],data.values()))
    assert ledger.keys()==inputs.keys()==ids
    counts=defaultdict(Counter); cost=Counter();statuses=Counter()
    for k in sorted(ids):
        row=queue[k]; x=ledger[k]; inp=inputs[k];teacher=x['teacher']
        family=row['category']+str(len(row['options']))
        z=counts[family];z['questions']+=1
        assert not {'answer','category','source_group','teacher','state'} & inp.keys()
        pick=lambda v:'ABCD'[v.index(max(v))]
        a=pick(row['logits']);b=pick(read(run/'student'/(k+'.json'))['logits'])
        assert a==x['direct'] and b==x['tool_answer']
        obs=read(run/'results'/(k+'.json'))['observation']
        if obs['status']=='ok':
            assert sha256(inp['observation'])==obs['proposed_image_sha256'];z['available']+=1
        else:assert inp['observation'] is None and a==b
        y=gold[k]; z['direct_correct']+=a==y;z['forced_correct']+=b==y
        z['fixed']+=a!=y and b==y;z['broken']+=a==y and b!=y
        assert (k in hard)==(a!=y or a!=b)
        if k in demos:
            assert demos[k]['answer']==y
            if demos[k]['action']=='tool':assert a!=y and b==y and obs['status']=='ok'
            else:assert a==y
        z['teacher_valid']+=teacher['valid']; z['teacher_called']+=teacher['action']=='tool'
        z['teacher_correct']+=teacher['answer']==y
        z['teacher_direct_student_needs_tool']+=teacher['action']=='answer' and a!=y and b==y
        for file in (run/'items'/k).glob('*_attempts/*.json'):
            rec=read(file);usage=rec.get('raw',{}).get('usage') or {}
            statuses[rec['status']]+=1
            cost['physical_attempts']+=1
            for key in ('prompt_tokens','completion_tokens','total_tokens'):cost[key]+=usage.get(key,0) or 0
            cost['seconds_sum']+=rec.get('seconds',0)
    out.mkdir(parents=True,exist_ok=True)
    atom(out/'audit.json',dict(stage=stage,run=str(run.resolve()),groups=counts,api_cost=cost,status=statuses,
         estimates_full_attempts=round(cost['physical_attempts']*2247/len(ids)),price='billing unavailable',
         frozen_protocol=protocol,input_bindings={n:sha256(run/stage/(n+'.jsonl')) for n in data}))
    for name in data:
        (out/(name+'.jsonl.gz')).write_bytes(gzip.compress((run/stage/(name+'.jsonl')).read_bytes(),mtime=0))
    print(json.dumps(dict(groups=counts,cost=cost)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('stage',choices=['smoke','full']);p.add_argument('out',type=Path)
    args=p.parse_args();audit(args.run,args.stage,args.out)
