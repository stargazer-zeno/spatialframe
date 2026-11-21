"""Publish a compact Chinese validation report from a completed native RL run.

Usage: report_native_answer_rl.py RUN NEW_DIRECTORY. Reads six final adapters'
verified scores/updates and raw predictions, writes paired counts, cost and hashes.
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import shutil

from mirrorframe.io import sha256, read_jsonl, write_json, write_jsonl
from native_answer_rl import DATA, SEEDS, read


def publish(run,dest):
    m=read(run/'metrics.json')
    labels={r['id']:r['answer'] for r in read_jsonl(DATA/'val_gold.jsonl')}
    val=read_jsonl(run/'val_views.jsonl')
    init={r['id']:'ABCD'[r['reference'].index(max(r['reference']))] for r in val}
    rows=[dict(id=r['id'],answer=labels[r['id']],init=init[r['id']],used_tool=r['used']) for r in val]
    costs={}
    models={}
    audit={}
    table=[]
    for seed in SEEDS:
        pred={}
        for arm in ('RL','SFT'):
            name=f'{arm}_{seed}'
            d=run/name
            info=m['arms'][name]['training']
            path=d/'adapter/adapter_model.safetensors'
            assert sha256(path)==info['weights_sha256']
            models[name]=dict(path=str(path.resolve()),sha256=info['weights_sha256'],
                              predictions_sha256=sha256(d/'predictions.jsonl'),trajectory_sha256=sha256(d/'trajectory.jsonl'))
            preds=read_jsonl(d/'predictions.jsonl')
            pred[arm]=[]
            for raw,row in zip(preds,rows,strict=True):
                letter='ABCD'[raw['logits'].index(max(raw['logits']))]
                assert row['id']==raw['id'] and letter==raw['prediction']
                row[name]=letter
                pred[arm].append(letter==row['answer'])
            costs[name]=dict(train_seconds=info['seconds'],peak_bytes=info['peak_bytes'])
        baseline=[r['init']==r['answer'] for r in rows]
        for other,ref in [('init',baseline),('sft',pred['SFT'])]:
            audit[f'RL_{seed}-{other}']=dict(fixed=sum(b and not a for a,b in zip(ref,pred['RL'])),
                                            broken=sum(a and not b for a,b in zip(ref,pred['RL'])))
        table.append(f"| {seed} | {sum(pred['RL'])}/556 | {sum(pred['SFT'])}/556 | {sum(pred['RL'])-sum(baseline):+d} | {sum(pred['RL'])-sum(pred['SFT']):+d} |")
    attempts=Counter()
    for file in (run/'items').glob('*/*_attempts/*.json'):
        reply=read(file)
        attempts.update(calls=1,seconds=reply.get('seconds',0),reported_tokens=((reply.get('raw') or {}).get('usage') or {}).get('total_tokens',0))
    dest.mkdir(parents=True,exist_ok=False)
    for file in ['metrics.json','protocol.json','bindings.json']:
        shutil.copy2(run/file,dest/file)
    write_jsonl(dest/'paired.jsonl',rows)
    write_json(dest/'audit.json',dict(models=models,paired_changes=audit,train_cost=costs,tool_attempt_cost=attempts))
    parts=['# 原题固定路由回答 RL 验证','',
           '用途：比较同一冻结路由与训练曝光下的回答 RL、匹配追加 SFT 和训练前起点。逐题字母见 paired.jsonl，权重、变更题数及训练成本见 audit.json。','',
           '|种子|RL 正确|追加 SFT 正确|RL 相对起点净正确|RL 相对追加 SFT 净正确|','|---|---:|---:|---:|---:|',*table,'',
           f"起点 382/556。2247 道训练原题中请求工具 {m['train_requested']} 次，有效观察 {m['train_used']} 道；其余使用原图。每组 1 轮、562 次优化，验证集选择的路由阈值固定为 0.75。",'']
    for k,v in m['paired'].items():
        a,b=v['ci95']
        parts.append(f"{k} 平均净变化 {v['mean_net_questions']:+.2f} 题，来源配对 95% 开发区间 {100*a:+.2f} 至 {100*b:+.2f} 个百分点。")
    parts+=['','给定每题的同一份路由输入，此轮只更新语言 LoRA。训练种子与源图抽样波动分开报告。全部种子均计入主结果。556 题曾用于工具路由选型，结果属于开发验证。','',f'NAS 完整运行及每步轨迹：{run.resolve()}。']
    (dest/'README.md').write_text('\n'.join(parts)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('destination',type=Path)
    a=p.parse_args()
    publish(a.run,a.destination)
