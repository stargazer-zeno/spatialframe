"""Audit and report the shared agent SFT, optionally diagnosing a collapsed or degraded route.

Run with RUN and plan-diagnostic, diagnostic-candidates, diagnostic-api, diagnostic-marked
or report. Development evidence is kept distinct from policy-requested deployment costs.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import shutil

from mirrorframe.evaluate import bootstrap
from unified_native_sft import BASE,DATA,OLD,atom,evaluate,read,read_jsonl,sha256,tools_stage,write_jsonl


def index(path):
    rows=read_jsonl(path)
    keyed={r['id']:r for r in rows}
    assert len(rows)==len(keyed)
    return keyed


def pick(logits):
    return 'ABCD'[logits.index(max(logits))]


def collect(run):
    routes=index(run/'route.jsonl')
    dev=index(run/'dev.jsonl')
    marked=index(run/'marked.jsonl')
    gold=index(DATA/'val_gold.jsonl')
    base=index(BASE/'sft.jsonl')
    assert sha256(DATA/'val_gold.jsonl')==read(BASE/'protocol.json')['evaluation']['val_gold.jsonl']
    assert sha256(BASE/'sft.jsonl')==read(BASE/'paired.json')['hashes']['sft.jsonl']
    assert len(gold)==556 and gold.keys()==routes.keys()==dev.keys()==base.keys()
    assert marked.keys()=={k for k,v in routes.items() if v['request']}
    groups=defaultdict(Counter);paired=[]
    for k,g in gold.items():
        r=routes[k]; m=marked.get(k,{})
        assert (r['action_logits'][1]>r['action_logits'][0])==r['request']
        direct=pick(r['direct']); auto=pick(m['marked']) if m.get('available') else direct
        y=g['answer']
        rec=dict(total=1,baseline=int(base[k]['prediction']==y),direct=int(direct==y),auto=int(auto==y),
                 requests=int(r['request']),available=int(bool(m.get('available'))),fixed=int(direct!=y and auto==y),
                 broken=int(direct==y and auto!=y))
        for group in ('all',g['family']):groups[group].update(rec)
        paired.append(dict(id=k,family=g['family'],answer=y,baseline=base[k]['prediction'],direct=direct,auto=auto,
                           request=r['request'],available=bool(m.get('available')),failure=m.get('failure')))
    return paired,groups


def plan(run):
    paired,groups=collect(run); d=run/'diagnostic';d.mkdir()
    why=[k for k,v in groups.items() if v['requests']/v['total']<.05 or v['requests']/v['total']>.95 or v['auto']<v['baseline']]
    atom(d/'plan.json',dict(trigger=why))
    if not why:return
    rows=read_jsonl(run/'dev.jsonl')
    for name in ('dev.jsonl','protocol.json'):
        shutil.copyfile(run/name,d/name)
    shutil.copytree(run/'formal/adapter',d/'formal/adapter')
    shutil.copyfile(run/'formal/result.json',d/'formal/result.json')
    write_jsonl(d/'packet.jsonl',rows)
    for sub in ('results','items','human_candidates'):
        (d/sub).mkdir()
    for r in rows:
        k=r['id']
        result=run/'results'/(k+'.json')
        if result.exists():
            shutil.copyfile(result,d/'results'/result.name)
            folder=run/'items'/k
            if folder.exists():shutil.copytree(folder,d/'items'/k)
        p=OLD/'human_candidates'/(k+'.json')
        if p.exists():
            c=read(p);assert c['image_sha256']==r['image_sha256'] and c['public_question']==r['question'] and sha256(c['sheet'])==c['sheet_sha256']
            shutil.copyfile(p,d/'human_candidates'/p.name)


def report(run):
    paired,groups=collect(run); d=run/'diagnostic'
    diag=None
    if read(d/'plan.json')['trigger']:
        diag=index(d/'marked.jsonl');assert len(diag)==556
        for x in paired:
            rec=diag[x['id']]
            forced=pick(rec['marked']) if rec['available'] else x['direct']
            y=x['answer'];x['forced_tool']=forced
            for g in ('all',x['family']):
                groups[g].update(force_ok=int(forced==y),missed_fixes=int(not x['request'] and forced==y and x['direct']!=y),
                                 all_tool_fixed=int(forced==y and x['direct']!=y),all_tool_broken=int(forced!=y and x['direct']==y))
    training=read_jsonl(run/'train.jsonl');flat=[];logs=sorted((run/'formal/steps').glob('*.json'))
    for p in logs:flat.extend(read(p)['samples'])
    assert len(logs)==231 and [t['id'] for t in flat]==[r['target']['id'] for r in training]
    assert all(t['mask']==p['target'].get('mask_action',False) and t['action']==p['target']['action'] for t,p in zip(flat,training))
    counts=Counter((t['action'],t['mask']) for t in flat)
    assert counts=={('answer',True):1248,('answer',False):486,('tool',False):108}
    sources={r['id']:r['source_group'] for r in read_jsonl(DATA/'sources.jsonl') if r['split']=='val'}
    ci={}
    for comparator in ('direct','baseline'):
        by=defaultdict(list)
        for p in paired:
            by[sources[p['id']]].append(int(p['auto']==p['answer'])-int(p[comparator]==p['answer']))
        ci[comparator]=bootstrap(by)
    out=run/'delivery';out.mkdir(exist_ok=True)
    (out/'paired.jsonl.gz').write_bytes(gzip.compress(''.join(json.dumps(p)+'\n' for p in paired).encode(),mtime=0))
    for name in ('route','marked'):
        (out/(name+'.jsonl.gz')).write_bytes(gzip.compress((run/(name+'.jsonl')).read_bytes(),mtime=0))
    atom(out/'metrics.json',dict(groups=groups,paired_ci95=ci,diagnostic=read(d/'plan.json'),weights=read(run/'formal/result.json'),
        train_labels=dict(answer=1842,action=594),raw=str(run),hashes={p.name:sha256(p) for p in [run/'route.jsonl',run/'marked.jsonl',run/'protocol.json',run/'formal/adapter/adapter_model.safetensors']}))
    shutil.copyfile(run/'protocol.json',out/'protocol.json')
    if diag is not None:
        (out/'forced_tool.jsonl.gz').write_bytes(gzip.compress((d/'marked.jsonl').read_bytes(),mtime=0))
    shutil.copyfile(run/'smoke_verify.json',out/'smoke_verify.json')
    with gzip.open(out/'training_steps.jsonl.gz','wt') as dst:
        for path in logs:print(json.dumps(read(path)),file=dst)
    lines=['# 统一 Agent SFT 开发评估','同一语言 LoRA 对人物与动物执行一次可选视觉调用。原顺序验证集为 556 题，未使用官方测试。','| 题型 | 分母 | 原图 SFT | 新权重强制直答 | 自主 | 请求 | 可用 | 纠错 | 致错 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in ('all','human2','animal2','animal4'):
        v=groups[k];lines.append('| '+k+' | '+' | '.join(str(v[f]) for f in ('total','baseline','direct','auto','requests','available','fixed','broken'))+' |')
    body='\n'.join(lines[2:])
    (out/'README.md').write_text('\n\n'.join(lines[:2]+[body,'首步动作单独按 A／B 打分，终答使用原题有效选项分数。1842 条终答监督、594 条动作监督，1 轮 231 次优化更新，末次权重独立重载。逐题配对、来源组区间、诊断及 NAS 位置见同目录数据。'])+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);parser.add_argument('stage')
    a=parser.parse_args();run=a.run.resolve();d=run/'diagnostic'
    if a.stage=='plan':plan(run)
    elif a.stage=='report':report(run)
    elif read(d/'plan.json')['trigger']:
        if a.stage=='marked':evaluate(d,'marked')
        elif a.stage=='api':tools_stage(d,'api')
        elif a.stage=='candidates':
            if any(r['route']=='limb_v3' and not (d/'human_candidates'/(r['id']+'.json')).exists() for r in read_jsonl(d/'packet.jsonl')):tools_stage(d,'candidates')
        else:raise ValueError(a.stage)
