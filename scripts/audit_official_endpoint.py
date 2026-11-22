"""Independently verify original and all-order predictions, and publish compact official results.

Run after the endpoint grader with RUN and a fresh report directory. Recomputes
counts from returned letters mapped to the original option, and bootstraps by source.
"""
from collections import Counter, defaultdict
import argparse
import gzip
import json
from pathlib import Path
import shutil
import numpy as np
from native_official_endpoint import DATA, SEEDS, read_jsonl, read, sha256, write_json


def keyed(path):
    rows=read_jsonl(path)
    result={(r['id'],r['shift']):r for r in rows}
    assert len(rows)==len(result)
    for r in rows:
        assert r['prediction']=='ABCD'[r['logits'].index(max(r['logits']))]
    return result


def audit(run,out):
    scores=read(run/'metrics.json')
    source={r['id']:r['source_group'] for r in read_jsonl(DATA/'sources.jsonl') if r['split']=='test'}
    gold={r['id']:r for r in read_jsonl(DATA/'test_gold.jsonl')}
    raw,init=[keyed(run/(s+'.jsonl')) for s in ('raw','Init')]
    routes=read_jsonl(run/'routes.jsonl')
    assert len(routes)==len(gold)==len(source)==1107
    animals={s:{a:keyed(run/(a+'_'+str(s)+'.jsonl')) for a in ('RL','SFT')} for s in SEEDS}
    paired=[]
    reasons=Counter()
    for r in routes:
        k=r['id']; g=gold[k]; n=g['n']; human=r['category']=='human'
        assert n==len(r['options']) and human==(g['family']=='human2')
        obs=read(run/'results'/(k+'.json'))['observation'] if r['requested'] else {}
        used=obs.get('status')=='ok'
        reasons['available' if used else str(obs.get('failure','not_requested'))]+=1
        preds=defaultdict(list)
        for i in range(n):
            key=k,i
            assert init[key]['used']==used
            preds['Init'].append(init[key]['prediction'])
            preds['D'].append(raw[key]['prediction'])
            for seed,models in animals.items():
                for arm,model in [('RL','RL'),('CE','SFT')]:
                    pred=init[key][arm] if human else models[model][key]['prediction']
                    preds[f'{arm}_{seed}'].append(pred)
        def flags(p):
            ok=[r['options'][('ABCD'.index(a)+i)%n]==r['options']['ABCD'.index(g['answer'])] for i,a in enumerate(p)]
            return [int(ok[0]),int(all(ok))]
        paired.append(dict(id=k,family=g['family'],source=source[k],requested=r['requested'],used=used,
                           predictions=preds,ok={name:flags(p) for name,p in preds.items()}))
    for name,records in scores.items():
        for j,order in enumerate(('original','circular')):
            official=records[order]
            assert official['correct']==sum(r['ok'][name][j] for r in paired) and official['total']==len(paired)
            for family,value in official['by_family_total'].items():
                subset=[r for r in paired if r['family']==family]
                assert value==len(subset) and official['by_family_correct'].get(family,0)==sum(r['ok'][name][j] for r in subset)
    ci={}
    for j,order in enumerate(('original','circular')):
        ci[order]={}
        for target in ('Init','CE'):
            groups=defaultdict(list)
            fixed=broken=0
            for r in paired:
                diffs=[r['ok'][f'RL_{s}'][j]-r['ok'][target if target=='Init' else f'CE_{s}'][j] for s in SEEDS]
                groups[r['source']].append(np.mean(diffs))
                fixed+=diffs.count(1);broken+=diffs.count(-1)
            sums=np.array([sum(v) for v in groups.values()]); sizes=np.array([len(v) for v in groups.values()])
            idx=np.random.default_rng(20260920).integers(0,len(groups),size=(2000,len(groups)))
            ci[order][target]=dict(delta_pp=100*sums.sum()/sizes.sum(),
                ci95_pp=np.quantile(100*sums[idx].sum(axis=1)/sizes[idx].sum(axis=1),[.025,.975]).tolist(),
                fixed_mean=fixed/3,broken_mean=broken/3)
    out.mkdir(parents=True,exist_ok=False)
    compact=''.join(json.dumps(p)+'\n' for p in paired).encode()
    (out/'paired.jsonl.gz').write_bytes(gzip.compress(compact,mtime=0))
    for f in ('protocol.json','metrics.json'):
        shutil.copyfile(run/f,out/f)
    files=['raw','routes','packet','Init',*[a+'_'+str(s) for s in SEEDS for a in ('RL','SFT')]]
    write_json(out/'audit.json',dict(intervals=ci,tool=reasons,source_groups=len(set(source.values())),
        run=str(run.resolve()),raw_sha256={f:sha256(run/(f+'.jsonl')) for f in files}))
    table=['| 策略 | 原顺序答对 | 全部换序答对 | 人物原顺序 | 动物原顺序 |','|---|---:|---:|---:|---:|']
    for name in scores:
        o=scores[name]['original']; h=o['by_family_correct'].get('human2',0)
        table.append(f"| {name} | {o['correct']} | {scores[name]['circular']['correct']} | {h} | {o['correct']-h} |")
    lines=['# 官方 1107 道原题冻结终评','本报告用于核对同输入的 RL 与监督对照。三组共用人物头，各自使用配对动物权重；每个种子的分母为 1107。','\n'.join(table)]
    for order,values in ci.items():
        for target,v in values.items():
            lo,hi=v['ci95_pp']
            lines.append(f"{order} 下 RL 相对 {target} 的平均差为 {v['delta_pp']:+.2f} 个百分点，按来源组重抽样的 95% 区间为 [{lo:+.2f}, {hi:+.2f}]。")
    lines.append(f"沿用已发布权重、阈值及工具；原顺序触发工具，各换序共享观察。共请求 {sum(r['requested'] for r in paired)} 次，通过并使用 {sum(r['used'] for r in paired)} 次。失败题全部进入分母。测试未参与本轮训练或选型；历史标注及兼容的工具缓存可能覆盖测试图，不能宣称全新来源独立验证。")
    lines.append('完整 NAS 运行与原始输出哈希见 audit.json，逐题原顺序与换序预测见 paired.jsonl.gz。')
    (out/'README.md').write_text('\n\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    audit(a.run,a.out)
