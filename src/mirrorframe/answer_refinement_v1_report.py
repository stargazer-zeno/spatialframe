"""Recovery delivery: original v2 scoring, separate artifact and report paths.

Called after the controller exits by finish_answer_bandit_v2. Reads saved raw,
never reruns inference or selects models on endpoint. Writes compact evidence,
all candidates, per-seed outcomes and explicitly qualified conclusions.
"""
from collections import defaultdict,Counter
import gzip
import html
import json
import os
from pathlib import Path
import shutil
from urllib.parse import quote
import numpy as np
from .answer_refinement_v1 import ROOT,SEEDS,protocol,ART
from .io import read_jsonl,write_json,sha256


def summarize(rows,items,labels):
    by={r['question_id']:r for r in rows};pairs=defaultdict(list)
    if len(by)!=len(rows) or set(by)!={r['question_id'] for r in items}:raise ValueError('endpoint score denominator')
    for i in items:pairs[i['source_group']].append(int(by[i['question_id']]['semantic_answer']==labels[i['question_id']]))
    if any(len(v)!=2 for v in pairs.values()):raise ValueError('not paired')
    def subset(rr):return dict(n=len(rr),correct=sum(by[i['question_id']]['semantic_answer']==labels[i['question_id']] for i in rr))
    result=dict(n=len(rows),correct=sum(sum(v) for v in pairs.values()),pair_n=len(pairs),pairs=sum(all(v) for v in pairs.values()),
        calls=sum(r['deployment_tool_requests'] for r in rows),recorded_component_seconds=sum(r['deployment_recorded_seconds'] for r in rows),
        frames={f:subset([i for i in items if i['frame']==f]) for f in ('body','screen')},
        body_recall={s:subset([i for i in items if i['frame']=='body' and labels[i['question_id']]==s]) for s in ('left','right')},
        answers=dict(Counter(r['semantic_answer'] for r in rows)),input_tokens=sum(len(r['record']['input_ids']) for r in rows),visual_tokens=sum(r['record']['visual_tokens'] for r in rows))
    return result,pairs


def compare_seed_average(after,before,draw):
    # Shape seed x source x two questions; sources, never seed-question rows, sampled.
    a=np.asarray(after,dtype=float);b=np.asarray(before,dtype=float)
    q=(a-b).mean(axis=(0,2));pair=(a.prod(2)-b.prod(2)).mean(0)
    return dict(mean_question_gain=float((a-b).sum((1,2)).mean()),mean_pair_gain=float((a.prod(2)-b.prod(2)).sum(1).mean()),
        question_delta_ci95=np.quantile(q[draw].mean(1),[.025,.975]).tolist(),pair_delta_ci95=np.quantile(pair[draw].mean(1),[.025,.975]).tolist())


def archive(run):
    manifest={};run=Path(run)
    for path in sorted(run.rglob('*')):
        if not path.is_file() or path.suffix not in ('.json','.jsonl','.log'):continue
        relative=path.relative_to(run)
        if any(x in ('adapter','source_snapshot') for x in relative.parts):continue
        dest=ART/'completed'/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        digest=sha256(path)
        if path.suffix=='.jsonl':
            dest=dest.with_suffix('.jsonl.gz')
            with path.open('rb') as src,dest.open('wb') as dst:
                with gzip.GzipFile(fileobj=dst,mode='wb',mtime=0) as z:shutil.copyfileobj(src,z)
        else:shutil.copyfile(path,dest)
        manifest[str(dest.relative_to(ART))]=dict(source=str(path),source_sha256=digest,stored_sha256=sha256(dest),gzip=path.suffix=='.jsonl')
    write_json(ART/'compact_manifest.json',dict(run=str(run),files=manifest))


def training_curves(run,out):
    """Export every actual step, including incomplete workers, without smoothing."""
    import csv
    names=('learning_rate','loss','mean_kl','gradient_norm','variance_groups')
    records=[];panels=[]
    for path in sorted(Path(run).glob('*/steps.jsonl')):
        rows=read_jsonl(path);job=path.parent.name
        records.extend(dict(job=job,**{k:r[k] for k in ('step','epoch')+names}) for r in rows)
        if not rows:continue
        parts=[]
        for j,key in enumerate(names):
            values=[r[key] for r in rows];lo=min(values);hi=max(values);span=max(hi-lo,1e-12);top=30+j*135
            points=' '.join(f'{55+690*(r["step"]-1)/max(1,rows[-1]["step"]-1):.2f},{top+95-85*(v-lo)/span:.2f}' for r,v in zip(rows,values))
            parts.append(f'<text x="8" y="{top}">{key} [{lo:.5g}, {hi:.5g}]</text><polyline points="{points}" fill="none" stroke="#246" stroke-width="1"/>')
        svg='<svg xmlns="http://www.w3.org/2000/svg" width="800" height="720">'+''.join(parts)+'</svg>'
        (out/(job+'.svg')).write_text(svg);panels.append(f'<h2>{html.escape(job)}</h2><img src="{quote(job)}.svg">')
    with (out/'training_curves.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['job','step','epoch',*names]);w.writeheader();w.writerows(records)
    (out/'training_curves.html').write_text('<!doctype html><meta charset="utf-8"><title>Actual training steps</title>'+''.join(panels))


def report(run):
    p,f,c=protocol();run=Path(run);state=json.loads((run/'controller.json').read_text());out=ART/'results';out.mkdir(exist_ok=True)
    if state['active']:raise ValueError('active controller children')
    training_curves(run,out)
    result=dict(status=state['status'],gpu_wall_seconds=state['gpu_wall_seconds'],endpoint_opened=(run/'endpoint').exists(),evidence_verified=False)
    lines=['# SFT后回答RL：固定一轮的适应性开发对照','','用途：汇总真实训练、选型和已暴露72题的固定重复评价；沿用已查看结果的72题，属于适应性开发；类别偏斜，不证明独立泛化。','',f"计算终态：{state['status']}；GPU占卡墙钟合计 {state['gpu_wall_seconds']/3600:.3f} 小时。"]
    if (ART/'candidates.json').exists():
        candidates=json.loads((ART/'candidates.json').read_text());result['candidates']=candidates
        lines+=['','|方法|LR|KL|轮次|开发正确/104|完整对/52|','|---|---:|---:|---:|---:|---:|']
        for r in candidates['rows']:lines.append(f"|{r['arm']}|{r['lr']}|{r['beta']}|{r['epoch']}|{r['correct']}|{r['pairs']}|")
    if (ART/'selection.json').exists():
        selected=json.loads((ART/'selection.json').read_text());result['selection']=selected
        lines+=['','固定选择：`'+json.dumps({a:{k:v[k] for k in ('lr','beta','epoch','correct','pairs')} for a,v in selected['selected'].items()},ensure_ascii=False)+'`']
    # All repeat development scores shown, none used to pick a seed.
    repeat_dev={}
    for seed in SEEDS:
        for arm in ('RL','SFT'):
            path=run/f'dev_repeat_{arm}_{seed}/status.json'
            if path.exists():
                s=json.loads(path.read_text())
                if s['status']=='complete':repeat_dev[f'{arm}_{seed}']=s['epochs'][-1]['metrics']
    result['repeat_dev']=repeat_dev
    lines+=['','三种子开发集记录（不选最佳种子）：`'+json.dumps(repeat_dev,ensure_ascii=False)+'`','','完整逐步训练曲线与CSV：artifacts/answer_refinement_v1/results/training_curves.html。']
    ep=run/'endpoint';estate=json.loads((ep/'status.json').read_text()) if (ep/'status.json').exists() else {}
    if estate.get('status')=='complete':
        if sha256(ep/'raw.jsonl')!=estate['raw_sha256']:raise ValueError('endpoint raw changed')
        items=read_jsonl(ART/'endpoint.jsonl');labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};rows=read_jsonl(ep/'raw.jsonl')
        cells=defaultdict(list)
        for row in rows:cells[row['arm']+'/'+row['mode']].append(row)
        expected={a+'/'+m for a in ['Init']+[f'{a}_{s}' for s in SEEDS for a in ('W','RL','SFT')] for m in ('D','R','RO')}
        if len(rows)!=2160 or set(cells)!=expected:raise ValueError('endpoint grid')
        metrics={};groups={}
        for key,rr in cells.items():metrics[key],groups[key]=summarize(rr,items,labels)
        sources=sorted({i['source_group'] for i in items});rng=np.random.default_rng(20261123);draw=rng.integers(0,36,size=(2000,36))
        def array(key):return [groups[key][s] for s in sources]
        after=[array(f'RL_{s}/R') for s in SEEDS]
        comparisons={}
        for name in ('Init','SFT','W','D','RO'):
            before=[array('Init/R' if name=='Init' else f'{name}_{s}/R' if name in ('SFT','W') else f'RL_{s}/{name}') for s in SEEDS]
            comparisons[name]=compare_seed_average(after,before,draw)
        means={}
        for arm in ('W','RL','SFT'):
            for mode in ('D','R','RO'):
                mm=[metrics[f'{arm}_{s}/{mode}'] for s in SEEDS]
                means[arm+'/'+mode]={k:dict(mean=float(np.mean([v[k] for v in mm])),minimum=min(v[k] for v in mm),maximum=max(v[k] for v in mm)) for k in ('correct','pairs')}
        signal=all(comparisons[n]['mean_pair_gain']>0 and comparisons[n]['mean_question_gain']>=0 for n in ('Init','SFT','W'))
        positive_seeds=sum(metrics[f'RL_{s}/R']['pairs']>metrics['Init/R']['pairs'] and metrics[f'RL_{s}/R']['pairs']>metrics[f'SFT_{s}/R']['pairs'] and metrics[f'RL_{s}/R']['pairs']>metrics[f'W_{s}/R']['pairs'] for s in SEEDS)
        strong=signal and all(comparisons[n]['pair_delta_ci95'][0]>0 for n in ('Init','SFT','W'))
        unique={r['tool']['actual_record']:r['tool'] for r in rows if r['tool']}
        result.update(metrics=metrics,means=means,comparisons=comparisons,observed_gain=bool(signal),repeatable_development_gain=bool(signal and positive_seeds>=2),positive_seeds=positive_seeds,stronger_interval_evidence=bool(strong),independent_generalization=False,
            physical_requests=len(unique),physical_backend_calls=sum(t['current_backend_calls'] for t in unique.values()),available_requests=sum(t['status']=='ok' for t in unique.values()),cache_hits=sum(t['cache_hits'] for t in unique.values()))
        lines+=['','|开发复评模型/模式|正确/72|完整对/36|部署请求|','|---|---:|---:|---:|']
        for key,v in metrics.items():lines.append(f"|{key}|{v['correct']}|{v['pairs']}|{v['calls']}|")
        lines+=['','三个种子平均及范围：`'+json.dumps(means,ensure_ascii=False)+'`','', '源图配对区间（先在源图内平均种子）：`'+json.dumps(comparisons,ensure_ascii=False)+'`','',
            f'观察到RL增益={signal}；至少两个种子的配对优势={positive_seeds}/3；可重复开发增益={signal and positive_seeds>=2}；区间更强支持={strong}。',
            '没有超过Init/SFT时不晋升RL模型。单指标改善伴随另一指标退化只报告权衡；不把开发选型收益冒充开发复评收益。']
        cards=[]
        indexed={(r['question_id'],r['arm'],r['mode']):r for r in rows}
        for item in items:
            q=item['question_id'];gold=labels[q];picture=[('原图',item['image'])];tool=indexed[q,'Init','R']['tool']
            if tool and tool['status']=='ok':picture.append(('实际现场V3',tool['view_path']))
            delta=sum(int(indexed[q,f'RL_{s}','R']['semantic_answer']==gold)-int(indexed[q,f'SFT_{s}','R']['semantic_answer']==gold) for s in SEEDS)
            change='improve' if delta>0 else 'harm' if delta<0 else 'same'
            shown={a+'/'+m:dict(answer=r['semantic_answer'],selected=r['selected'],logprobs=r['record']['logprobs']) for (qid,a,m),r in indexed.items() if qid==q}
            images=''.join('<figure><figcaption>'+title+'</figcaption><img loading="lazy" src="'+quote(os.path.relpath(path,out))+'"></figure>' for title,path in picture)
            cards.append('<article data-change="'+change+'"><h3>'+html.escape(q)+'</h3><p>'+html.escape(item['question'])+' 标签 '+gold+'</p>'+images+'<details><summary>30种真实类别概率与动作</summary><pre>'+html.escape(json.dumps(shown,ensure_ascii=False,indent=2))+'</pre></details></article>')
        (out/'review.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>回答RL v2开发复评</title><style>body{font:16px sans-serif;margin:24px}img{max-width:600px;max-height:320px}pre{white-space:pre-wrap}article{border-top:1px solid #aaa}</style><h1>72题开发复评：RL三种子相对SFT</h1><p>三类受限动作，非自由文本；历史暴露开发结果。</p><select id="filter"><option>all</option><option>improve</option><option>harm</option><option>same</option></select>'+''.join(cards)+'<script>document.getElementById("filter").onchange=function(){document.querySelectorAll("article").forEach(a=>a.hidden=this.value!=="all"&&a.dataset.change!==this.value)}</script></html>')
    else:
        result['endpoint_status']=estate.get('status','not_opened');lines+=['','开发复评未完整完成，不输出部分准确率，不据部分样本选模型。失败/预算及所有已完成训练见controller.json。']
    lines+=['','本轮到此停止，不扩展搜索、不自动启动下一实验。模型权重、原图、完整run及源码快照保留NAS；紧凑raw压缩副本与SHA、报告和协议进入Git。',
        '路由仍固定，RL只学习三类回答；等更新/等题目暴露不是等FLOPs。72题来源偏斜且历史暴露，不宣称独立泛化。']
    write_json(out/'results.json',result);(out/'report.md').write_text('\n'.join(lines)+'\n');(ROOT/'docs/answer_refinement_v1_report.md').write_text('\n'.join(lines)+'\n')
    archive(run)
    write_json(ART/'resource_index.json',dict(run=str(run),initial_adapter=c['initial_adapter'],models=json.loads((ART/'endpoint_freeze.json').read_text())['models'] if (ART/'endpoint_freeze.json').exists() else {},controller=state,
        transfer_required='all adapter weights, base/Init model, original images, full source snapshots, full runs and environment on NAS',git='protocol, compact gzip raw, metrics, source bindings and docs'))
    return result
