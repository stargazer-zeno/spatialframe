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


def verify_supervision(demo, difficult, teacher, a, b, y, available):
    """Check that all and only supported actions enter the training manifests."""
    fixed = a != y and b == y
    assert bool(difficult) == (a != y or a != b)
    if difficult:
        assert difficult['answer'] == y
    assert bool(demo) == (fixed or a == y)
    if fixed:
        assert available and demo['action'] == 'tool' and demo['answer'] == b
        expected = 'teacher' if teacher['action'] == 'tool' and teacher['answer'] == y else 'forced_student'
        assert demo['source'] == expected
    elif demo:
        assert demo['action'] == 'answer' and demo['answer'] == a
        assert demo['mask_action'] == (available and b == y)
    if fixed:
        return 'fixed'
    if a == y:
        return 'both_right' if b == y else 'broken'
    return 'both_wrong'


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
    assert ledger.keys()==inputs.keys()==ids and demos.keys()<=ids and hard.keys()<=ids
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
        state=verify_supervision(demos.get(k),hard.get(k),teacher,a,b,y,obs['status']=='ok')
        assert state==x['state'] and x['status']==obs['status']
        assert row['question']==inp['question'] and row['options']==inp['options']
        assert row['image']==inp['image'] and row['category']==x['category']
        first=read(run/'items'/k/'teacher_action.json')
        v=first.get('value') or {}
        act=v.get('action') if isinstance(v,dict) else None
        assert act==teacher['action']
        last=read(run/'items'/k/'teacher_final.json') if act=='tool' else first
        if teacher['valid']:
            assert last['status']=='ok' and last['value']['answer']==teacher['answer']
            assert last['raw']['model']==protocol['model']
        z['unavailable']+=obs['status']!='ok'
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
    header=['# 统一 Agent 训练轨迹交付','用途：读取本阶段生成的训练输入、示范、困难题和逐题核验记录。',f'范围 {stage}，共 {len(ids)} 题；SFT 示范 {len(demos)} 条，困难题 {len(hard)} 道。','|类型|题数|工具可用|直答正确|工具后正确|纠错|致错|教师调用|有效终答|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for family,z in sorted(counts.items()):
        header.append('| '+' | '.join([family,*[str(z[k]) for k in ('questions','available','direct_correct','forced_correct','fixed','broken','teacher_called','teacher_valid')]])+' |')
    body='\n'.join(header[3:])
    (out/'README.md').write_text('\n\n'.join(header[:3]+[body,f"实际 API 尝试 {cost['physical_attempts']} 次，返回用量合计 {cost['total_tokens']} tokens，金额缺少账单。按小批样本均值外推时三类占比与全量不同，估算只作参考。", 'inputs.jsonl.gz 提供原始输入与条件观察及裁剪框；demos.jsonl.gz 和 hard.jsonl.gz 为训练监督，按 ID 联结。工具图仅在请求后提供。ledger.jsonl.gz 保存处置、教师及学生逐题结果。失败项和技术错误详见 NAS 的 results/ 与 items/。',f'运行目录 {run.resolve()}。本阶段未训练模型。'])+'\n')
    print(json.dumps(dict(groups=counts,cost=cost)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('stage',choices=['smoke','full']);p.add_argument('out',type=Path)
    args=p.parse_args();audit(args.run,args.stage,args.out)
