"""Audit completed occlusion predictions and publish a Chinese review package.

Usage: python -m mirrorframe.occlusion_report. Frozen inputs and real raw outputs
produce matched-subset metrics, full-population coverage and a static review page.
"""
import base64
from collections import Counter
import html
import io
import json
from pathlib import Path

from .occlusion import ROOT, OLD, partition, verify
from .io import read_jsonl, write_jsonl, write_json, sha256
from .paired_report import score, transitions, unique
from .overlay_report import pair_transition
from .frame_pair_report import strict_answer


def summarize(gold, predictions):
    m,details=score(gold,predictions)
    m['correct']=sum(x['correct'] for x in details)
    m['pair_correct']=round(m['pair_accuracy']*m['pair_n'])
    p=unique(predictions)
    assert sum(strict_answer(p[r['sample_id']]['raw']['text'])==r['semantic_answer'] for r in gold)==m['correct']
    m['side_recall']={f:{s:dict(n=sum(r['frame']==f and r['semantic_answer']==s for r in gold),
        correct=sum(r['frame']==f and r['semantic_answer']==s and strict_answer(p[r['sample_id']]['raw']['text'])==s for r in gold))
        for s in ('left','right')} for f in ('body','screen')}
    m['prediction_distribution']={f:dict(Counter(str(strict_answer(p[r['sample_id']]['raw']['text'])) for r in gold if r['frame']==f)) for f in ('body','screen')}
    return m,details


def report():
    from PIL import Image
    protocol=verify();out=ROOT/'results'
    if out.exists():raise FileExistsError('preserve previous report')
    index=json.loads((ROOT/'evaluation.json').read_text());run=Path(index['path'])
    assert index['status']=='complete' and sha256(run/'predictions.jsonl')==index['raw_sha256']
    config=json.loads((run/'config.json').read_text());assert config['protocol_sha256']==sha256(ROOT/'protocol.json')
    inputs=unique(read_jsonl(ROOT/'eval_inputs.jsonl'));valid={sid for sid,r in inputs.items() if r['status']=='available'}
    raw=read_jsonl(run/'predictions.jsonl');assert len(raw)==index['records']==2*len(valid)
    pred={g:unique([r for r in raw if r['group']==g]) for g in ('TARGET','BACKGROUND')}
    pred['C0']=unique(read_jsonl(OLD/'results/predictions_A.jsonl'))
    for group in ('TARGET','BACKGROUND'):
        assert set(pred[group])==valid
        for sid,r in pred[group].items():
            item=inputs[sid];view=item['views'][group]
            assert r['model_input']==dict(question=item['question'],observations={})
            assert r['image_path']==view['path'] and r['image_sha256']==view['sha256'] and r['prompt_sha256']==item['prompt_sha256']
            assert strict_answer(r['raw']['text'])==r['semantic_answer']
            assert r['raw']['generated_tokens']<=protocol['max_new_tokens']
            for key in ('input_tokens','visual_tokens'):assert r['raw'][key]==pred['C0'][sid]['raw'][key]
    out.mkdir();write_jsonl(out/'predictions_C0.jsonl',list(pred['C0'].values()))
    for g in ('TARGET','BACKGROUND'):write_jsonl(out/f'predictions_{g}.jsonl',list(pred[g].values()))
    sets=partition();sets.pop('train');sets['dev']=sets['dev_old']+sets['dev_new']
    metrics={};comparisons={};coverage={}
    for split,gold in sets.items():
        selected=[r for r in gold if r['sample_id'] in valid]
        coverage[split]=dict(total_questions=len(gold),available_questions=len(selected),unavailable_reasons=dict(Counter(inputs[r['sample_id']]['status'] for r in gold if r['sample_id'] not in valid)),
            C0_full=summarize(gold,[pred['C0'][r['sample_id']] for r in gold])[0])
        if not selected:metrics[split]={};comparisons[split]={};continue
        metrics[split]={};details={};comparisons[split]={}
        for g in ('C0','TARGET','BACKGROUND'):
            m,d=summarize(selected,[pred[g][r['sample_id']] for r in selected]);metrics[split][g]=m;details[g]=d
        for a,b in [('C0','TARGET'),('C0','BACKGROUND'),('TARGET','BACKGROUND')]:
            comparisons[split][a+'__'+b]=dict(**transitions(selected,details[a],details[b]),pairs=pair_transition(selected,details[a],details[b]),
                frames={f:transitions([r for r in selected if r['frame']==f],details[a],details[b]) for f in ('body','screen')})
    costs={g:dict(records=len(pred[g]),input_tokens=sum(r['raw']['input_tokens'] for r in pred[g].values()),
        visual_tokens=sum(r['raw']['visual_tokens'] for r in pred[g].values()),generated_tokens=sum(r['raw']['generated_tokens'] for r in pred[g].values()),
        component_seconds=sum(r['raw']['elapsed_seconds'] for r in pred[g].values()),peak_gpu_bytes=max((r['raw']['peak_gpu_bytes'] for r in pred[g].values()),default=0)) for g in ('TARGET','BACKGROUND')}
    result=dict(coverage=coverage,matched=metrics,comparisons=comparisons,costs=costs,primary='BACKGROUND minus TARGET on matched subset',evidence_verified=False)
    write_json(out/'metrics.json',result)
    write_json(out/'verification.json',dict(status='passed',actual_new_predictions=len(raw),matched_questions=len(valid),total_questions=len(inputs),
        input_and_token_identity=True,strict_raw_counts=True,protocol_sha256=sha256(ROOT/'protocol.json'),raw_sha256=index['raw_sha256']))
    write_json(out/'run_index.json',dict(evaluation=index,config=config,weights_location=protocol['adapter'],weights_in_git=False))
    lines=['# 目标视觉证据依赖诊断','', '用途：记录固定A模型的目标/背景遮挡开发实验。使用：结合冻结协议、raw、覆盖与逐题页复核。输入为现有辅助框和原图；不训练、不下载数据。','',
        '主效应为匹配可用样本上的BACKGROUND正确率减TARGET正确率；正值表示目标遮挡比背景遮挡更有害。缺背景不是模型答错，两组不回退原图。C0严格身份核验后复用历史A。','',
        '|划分|可用题/总题|C0正确|TARGET正确|BACKGROUND正确|C0配对|TARGET配对|BACKGROUND配对|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in sets:
        m=metrics[s];c=coverage[s]
        if m:lines.append(f"|{s}|{c['available_questions']}/{c['total_questions']}|"+'|'.join(str(m[g]['correct']) for g in ('C0','TARGET','BACKGROUND'))+'|'+'|'.join(str(m[g]['pair_correct']) for g in ('C0','TARGET','BACKGROUND'))+'|')
    lines+=['','|dev比较（后者−前者）|纠错|致错|单题差/95%区间|配对差/95%区间|','|---|---:|---:|---|---|']
    for name,c in comparisons['dev'].items():
        lines.append(f"|{name}|{c['wrong_to_right']}|{c['right_to_wrong']}|{100*c['net_accuracy_change']:.2f}pp / {[round(v*100,2) for v in c['net_change_ci95']]}|{100*c['pairs']['net_accuracy_change']:.2f}pp / {[round(v*100,2) for v in c['pairs']['net_change_ci95']]}|")
    lines+=['','缺失原因与全量C0、左右召回/预测分布、body/screen差异、校准及旧/新增dev、成本详见metrics.json。source_group配对bootstrap2000次，seed20260920。所有可用样本进入匹配分母，不按是否正确挑选；不可用样本保留在coverage及逐题页。','',
        '解释限制：遮挡改变图像分布，目标框可能包含周围上下文，指定主体框之外也可能有人。目标遮挡的灰块本身还暴露了目标大致位置。正差只支持两类区域干预的依赖差异，不证明纯目标信息效应或身体结构绑定；负差或无差也不能证明完全不看图。看相对C0的变化，避免将背景遮挡改善误称为目标遮挡损害。','',
        '沿用历史暴露的辅助标签，evidence_verified=false。没有独立泛化或新人工证据。PNG不做EXIF方向变换，与旧HFPolicy相同RGB解码；模型输入无框/身份/答案字段。组件累计时间不等于在线端到端延迟。完整run与派生PNG保留本任务NAS，紧凑raw/报告/协议随Git。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    cache={}
    def thumbnail(path):
        if path not in cache:
            with Image.open(path) as im:
                im=im.convert('RGB');im.thumbnail((280,280));buf=io.BytesIO();im.save(buf,format='JPEG',quality=80)
            cache[path]='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
        return cache[path]
    gold=unique(sets['calibration']+sets['dev'])
    cards=[]
    for sid,item in inputs.items():
        r=gold[sid];available=sid in valid
        answers={g:strict_answer(pred[g][sid]['raw']['text']) if sid in pred[g] else None for g in pred}
        change='unavailable' if not available else 'target_harm' if answers['BACKGROUND']==r['semantic_answer'] and answers['TARGET']!=r['semantic_answer'] else 'background_harm' if answers['TARGET']==r['semantic_answer'] and answers['BACKGROUND']!=r['semantic_answer'] else 'same'
        pics=[f'<figure><img src="{thumbnail(item["original"])}"><figcaption>C0</figcaption></figure>']
        if available:
            pics += [f'<figure><img src="{thumbnail(item["views"][g]["path"])}"><figcaption>{g}</figcaption></figure>' for g in ('TARGET','BACKGROUND')]
        raw_case={g:pred[g].get(sid) for g in pred}
        cards.append(f'<article data-split="{item["split"]}" data-frame="{r["frame"]}" data-change="{change}"><h3>{html.escape(sid)} · {item["split"]} · {r["frame"]}</h3><p>{html.escape(r["question"])}</p><p>参考答案：{r["semantic_answer"]}；C0 / TARGET / BACKGROUND：{answers["C0"]} / {answers["TARGET"]} / {answers["BACKGROUND"]}；{item["status"]}</p><div class="images">'+''.join(pics)+'</div><details><summary>原始回答与来源</summary><pre>'+html.escape(json.dumps(raw_case,ensure_ascii=False,indent=2))+'</pre></details></article>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>视觉证据依赖诊断</title><style>body{font:16px/1.6 system-ui;margin:24px;color:#172333}article{border-top:1px solid #bbb;padding:15px}figure{margin:8px}.images{display:flex;flex-wrap:wrap}pre{white-space:pre-wrap}select{margin:10px;padding:6px}</style><h1>固定A：目标遮挡与背景遮挡</h1><p>原图C0复用；匹配子集比较。不可用不是答错。历史暴露开发实验，辅助标签evidence_verified=false；不证明结构绑定。</p><select id="split"><option value="all">全部划分</option><option>calibration</option><option>dev_old</option><option>dev_new</option></select><select id="frame"><option value="all">全部参照系</option><option>body</option><option>screen</option></select><select id="change"><option value="all">全部变化</option><option value="target_harm">目标遮挡错／背景对</option><option value="background_harm">背景遮挡错／目标对</option><option value="same">正确性相同</option><option value="unavailable">不可用</option></select><span id="count"></span>'''+''.join(cards)+'''<script>function filter(){let n=0;document.querySelectorAll('article').forEach(a=>{let show=['split','frame','change'].every(k=>document.getElementById(k).value==='all'||document.getElementById(k).value===a.dataset[k]);a.hidden=!show;if(show)n++;});document.getElementById('count').textContent=n+'题';}document.querySelectorAll('select').forEach(x=>x.onchange=filter);filter();</script></html>'''
    (out/'review.html').write_text(page)
    write_json(out/'manifest.json',dict(files={str(f):sha256(f) for f in out.iterdir() if f.is_file()},generator='python -m mirrorframe.occlusion_report'))
    print(json.dumps({s:{g:dict(correct=m['correct'],pairs=m['pair_correct']) for g,m in ms.items()} for s,ms in metrics.items()}))


if __name__=='__main__':report()
