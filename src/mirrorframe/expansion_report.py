"""Verify expansion predictions and combine them with unchanged parent dev results.

Usage: python -m mirrorframe.expansion_report --run RUN --out NEW_DIRECTORY.
Reads completed raw predictions and actual tool observations; outputs compact
records, clustered metrics, screen calculators, costs and a read-only image page.
Agreement with assisted boxes is diagnostic, not independent localization truth.
"""
import argparse
from collections import Counter
import html
import json
import os
from pathlib import Path
import shutil
import statistics

from .io import read_jsonl, write_json, write_jsonl, sha256
from .paired_diagnostic import select, parse, model_input
from .paired_report import unique, score, transitions
from .overlay_report import pair_transition, sensitivity_answer
from .geometry import iou
from .fixed_tools import coordinate_answer
from .expansion_diagnostic import ROOT, DATA, VIEWS, GROUPS, prompt


def summary(values):
    values=sorted(values)
    return dict(n=len(values),total=sum(values),median=statistics.median(values) if values else None,
                p95=values[min(len(values)-1,int(.95*len(values)))] if values else None)


def calculate(gold, predictions, tools, comparisons):
    metrics,details={},{}
    for g in GROUPS:
        metrics[g],details[g]=score(gold,predictions[g])
    changes={}
    for a,b in comparisons:
        changes[a+'_'+b]=dict(**transitions(gold,details[a],details[b]),pairs=pair_transition(gold,details[a],details[b]),
            frames={f:transitions([r for r in gold if r['frame']==f],details[a],details[b]) for f in ('body','screen')})
    calculators=[]
    for r in gold:
        if r['frame']!='screen':continue
        reviewed=dict(status='ok',observations=model_input(r,'D')['observations'])
        calculators.append(dict(sample_id=r['sample_id'],gold=r['semantic_answer'],
            reviewed=coordinate_answer(reviewed),automatic=coordinate_answer(tools[r['sample_id']]),
            automatic_available=tools[r['sample_id']]['status']=='ok'))
    indexed={g:unique(predictions[g]) for g in GROUPS}
    toolrows=[tools[r['sample_id']] for r in gold]
    geometry=[]
    for r in gold:
        t=tools[r['sample_id']]
        if t['status']=='ok':
            geometry.append(dict(sample_id=r['sample_id'],target_iou=iou(r['target_box'],t['observations']['target_box']),
                owner_iou=iou(r['owner_box'],t['observations']['subject_box'])))
    cost=dict(tool_seconds=summary([t['elapsed_seconds'] for t in toolrows]),
        tool_calls=summary([t['tool_calls'] for t in toolrows]),
        tool_and_answer_seconds=summary([tools[sid]['elapsed_seconds']+r['raw']['elapsed_seconds'] for sid,r in indexed['CT'].items()]),
        limitation='Tool+answer subtotal excludes model initialization, rendering, GPU queue and report generation; not full end-to-end wall time.')
    sensitivity={g:dict(correct=sum(sensitivity_answer(indexed[g][r['sample_id']]['raw']['text'])==r['semantic_answer'] for r in gold),
        body_correct=sum(sensitivity_answer(indexed[g][r['sample_id']]['raw']['text'])==r['semantic_answer'] for r in gold if r['frame']=='body'),
        screen_correct=sum(sensitivity_answer(indexed[g][r['sample_id']]['raw']['text'])==r['semantic_answer'] for r in gold if r['frame']=='screen')) for g in GROUPS}
    return dict(groups=metrics,comparisons=changes,format_sensitivity=sensitivity,
        tools=dict(status_counts=dict(Counter(t['status'] for t in toolrows)),
                   failure_reasons=dict(Counter(t.get('error') for t in toolrows if t['status']!='ok')),
                   costs=cost,agreement_with_assisted_geometry=geometry,
                   geometry_scope='Descriptive agreement with tool-assisted reviewed labels, not independent tool calibration'),
        calculators=dict(n=len(calculators),reviewed_correct=sum(r['reviewed']==r['gold'] for r in calculators),
            automatic_correct=sum(r['automatic']==r['gold'] for r in calculators),
            automatic_available=sum(r['automatic_available'] for r in calculators),
            automatic_unknown=sum(r['automatic']=='unknown' for r in calculators),records=calculators,
            scope='Screen only; unavailable/equal coordinates unknown and scored wrong; body not evaluated by calculator'),
        evidence_verified=False,scope=f'{len(gold)//2} assisted dev sources, existing corpus exposure, one model/seed, no independent final'),details


def load(run):
    run=Path(run)
    protocol=json.loads((ROOT/'protocol.json').read_text())
    config=json.loads((run/'config.json').read_text())
    if config['protocol']!=protocol or config['protocol_sha256']!=sha256(ROOT/'protocol.json'):
        raise ValueError('protocol mismatch')
    if json.loads((run/'status.json').read_text())!=dict(status='complete',tool_records=len(select(read_jsonl(DATA),'dev'))+4,smoke_records=24,dev_records=len(select(read_jsonl(DATA),'dev'))*len(GROUPS)):
        raise ValueError('incomplete run')
    for name,digest in protocol['source_sha256'].items():
        if sha256(run/'source_snapshot'/name)!=digest:raise ValueError('source snapshot mismatch')
    if sha256(DATA)!=protocol['data_sha256']:raise ValueError('gold changed')
    inputs=json.loads((ROOT/'inputs.json').read_text())
    tools=unique(read_jsonl(run/'tools.jsonl'))
    if set(tools)!=set(inputs):raise ValueError('tool sample mismatch')
    for sid,t in tools.items():
        if t['image_sha256']!=inputs[sid]['image_sha256']:raise ValueError('tool image mismatch')
        if sha256(t['view_path'])!=t['view_sha256']:raise ValueError('actual tool view mismatch')
        if t['status']!='ok' and (t['observations'] or t['view_path']!=inputs[sid]['image']):
            raise ValueError('failure fallback changed')
    all_records={}
    for split in ('smoke','dev'):
        rows=select(read_jsonl(DATA),split)
        all_records[split]={}
        for g in GROUPS:
            records=read_jsonl(run/f'{split}_{g}.jsonl');indexed=unique(records)
            if set(indexed)!={r['sample_id'] for r in rows}:raise ValueError('prediction IDs differ')
            for r in rows:
                sid=r['sample_id'];p=indexed[sid];inp=inputs[sid]
                image=inp['review_image'] if g in ('VD','CR') else tools[sid]['view_path'] if g=='CT' else inp['image']
                if p['group']!=g or p['model_input']!=dict(question=r['question'],observations={}):raise ValueError('model input mismatch')
                if p['image_path']!=image or p['image_sha256']!=sha256(image):raise ValueError('answer image mismatch')
                if p['prompt_sha256']!=inp['prompt_sha256'][g]:raise ValueError('prompt mismatch')
                answer,reason=parse(p['raw']['text'])
                if (answer,reason)!=(p['semantic_answer'],p['reason']):raise ValueError('cached parsing mismatch')
                if p['raw']['generated_tokens']>protocol['max_new_tokens']:raise ValueError('token budget exceeded')
            all_records[split][g]=records
    return protocol,config,inputs,tools,all_records


def build(run,output):
    run,output=Path(run),Path(output)
    if output.exists():raise FileExistsError(output)
    protocol,config,inputs,tools,records=load(run)
    gold=select(read_jsonl(DATA),'dev')
    metrics,details=calculate(gold,records['dev'],tools,protocol['comparisons'])
    indexed={g:unique(records['dev'][g]) for g in GROUPS}
    for r in gold:
        sid=r['sample_id']
        if len({indexed[g][sid]['raw']['visual_tokens'] for g in GROUPS})!=1:raise ValueError('visual budget mismatch')
        if len({indexed[g][sid]['raw']['input_tokens'] for g in ('C0','CR','CT')})!=1:raise ValueError('same prompt budgets differ')
    fallback=[r['sample_id'] for r in gold if tools[r['sample_id']]['status']!='ok']
    audit=dict(equal_visual_tokens=True,equal_C_prompt_tokens=True,
        fallback_count=len(fallback),fallback_raw_changes=[sid for sid in fallback if indexed['C0'][sid]['raw']['text']!=indexed['CT'][sid]['raw']['text']])
    output.mkdir(parents=True)
    write_json(output/'metrics.json',metrics);write_json(output/'audit.json',audit)
    for split,groups in records.items():
        for g,rows in groups.items():write_jsonl(output/f'{split}_{g}.jsonl',rows)
    write_jsonl(output/'tools.jsonl',list(tools.values()))
    # Move no evidence: publish byte-identical copies for the generated review page.
    published={}
    for sid,t in tools.items():
        if t['status']=='ok':
            destination=VIEWS/(sid+'_automatic.png');shutil.copyfile(t['view_path'],destination)
            if sha256(destination)!=t['view_sha256']:raise ValueError('copied PNG differs')
            published[sid]=str(destination)
        else:published[sid]=t['view_path']
    write_json(output/'run_index.json',dict(run=str(run),config=config,
        raw_sha256={f'{s}_{g}.jsonl':sha256(run/f'{s}_{g}.jsonl') for s in records for g in GROUPS},
        tools_sha256=sha256(run/'tools.jsonl'),published_tool_views=published,full_run_in_git=False,images_in_git=False))
    cards=[];esc=html.escape
    for r in gold:
        sid=r['sample_id'];t=tools[sid]
        images=''.join(f'<figure><figcaption>{name}</figcaption><img loading="lazy" src="{esc(os.path.relpath(path,output))}"></figure>'
            for name,path in [('原图',inputs[sid]['image']),('审核框点',inputs[sid]['review_image']),('自动工具／失败回退',published[sid])])
        rows=''.join(f'<tr><td>{g}</td><td>{indexed[g][sid]["semantic_answer"]}</td><td>{indexed[g][sid]["semantic_answer"]==r["semantic_answer"]}</td><td><pre>{esc(indexed[g][sid]["raw"]["text"])}</pre></td></tr>' for g in GROUPS)
        cards.append(f'<article data-frame="{r["frame"]}" data-tool="{t["status"]}"><h2>{sid}</h2><p>{esc(r["question"])}；人工答案：{r["semantic_answer"]}（v3新增dev）</p><p>工具：{t["status"]} {esc(t.get("error",""))}</p><div class="views">{images}</div><table><tr><th>条件</th><th>严格答案</th><th>正确</th><th>原始输出</th></tr>{rows}</table><details><summary>真实工具调用与置信度</summary><pre>{esc(json.dumps(t,ensure_ascii=False,indent=2))}</pre></details></article>')
    document='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>真实自动工具固定流程核验</title><style>body{font-family:Arial,"WenQuanYi Micro Hei",sans-serif;max-width:1500px;margin:auto;padding:24px}article{border-top:2px solid #aaa;margin-top:32px}.views{display:flex;overflow:auto}figure{flex:0 0 480px;margin:8px}img{width:480px}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:6px}pre{white-space:pre-wrap}button{padding:8px;margin:5px}</style><h1>真实自动工具固定流程：六组开发对照</h1><p>只读。C0/CR/CT提示相同，分别使用原图／审核框点／真实自动工具框点。工具失败回退原图；审核数据是辅助来源，不是独立定位真值。</p><button onclick="filter('all')">全部</button><button onclick="filter('body')">body</button><button onclick="filter('screen')">screen</button><button onclick="filter('unavailable')">工具失败</button><span id="count"></span>'''+''.join(cards)+'''<script>function filter(v){let n=0;document.querySelectorAll('article').forEach(x=>{x.hidden=v!='all'&&x.dataset.frame!=v&&x.dataset.tool!=v;if(!x.hidden)n++});document.getElementById('count').textContent=n+'题'}filter('all')</script></html>'''
    (output/'review.html').write_text(document)
    # Parent data and predictions are reused only after hash and condition checks.
    parent_root=Path('artifacts/fixed_tool_v1')
    parent_protocol=json.loads((parent_root/'protocol.json').read_text())
    if sha256(parent_root/'protocol.json')!=protocol['parent_protocol_sha256']:raise ValueError('parent protocol changed')
    for key in ('groups','rules','model','model_download','packages','max_new_tokens','max_pixels','seed','controls'):
        if protocol[key]!=parent_protocol[key]:raise ValueError('incompatible parent condition: '+key)
    parent_gold=select(read_jsonl(parent_protocol['data']),'dev')
    if sha256(parent_protocol['data'])!=parent_protocol['data_sha256']:raise ValueError('parent gold changed')
    parent_results=parent_root/'results';parent_index=json.loads((parent_results/'run_index.json').read_text())
    if sha256(parent_results/'tools.jsonl')!=parent_index['tools_sha256']:raise ValueError('parent tools changed')
    parent_tools=unique(read_jsonl(parent_results/'tools.jsonl'))
    parent_predictions={}
    for g in GROUPS:
        p=parent_results/f'dev_{g}.jsonl'
        if sha256(p)!=parent_index['raw_sha256'][p.name]:raise ValueError('parent raw changed')
        parent_predictions[g]=read_jsonl(p)
        if set(unique(parent_predictions[g]))!={r['sample_id'] for r in parent_gold}:raise ValueError('parent IDs mismatch')
    if {r['sample_id'] for r in gold}&{r['sample_id'] for r in parent_gold}:raise ValueError('overlapping added dev')
    full_gold=select(read_jsonl('data/annotations/assisted_reviewed_v3/pairs.jsonl'),'dev')
    if unique(full_gold)!=unique(parent_gold+gold):raise ValueError('merged gold mismatch')
    combined={g:parent_predictions[g]+records['dev'][g] for g in GROUPS}
    full_metrics,_=calculate(full_gold,combined,{**parent_tools,**tools},protocol['comparisons'])
    write_json(output/'combined_metrics.json',full_metrics)
    write_json(output/'parent_reuse.json',dict(protocol_sha256=sha256(parent_root/'protocol.json'),raw_sha256=parent_index['raw_sha256'],tools_sha256=parent_index['tools_sha256'],parent_questions=len(parent_gold),new_questions=len(gold),parent_rerun=False))
    lines=['# 扩充开发集六组评价','','用途：核查新增及合并dev的固定方法结果；非独立final，不含训练。','']
    for label,gg,mm in [('新增48对',gold,metrics),('合并80对',full_gold,full_metrics)]:
        n=len(gg);pairs=n//2
        lines += [f'## {label}','','|组|正确/题数|body|screen|配对|格式失败|','|---|---:|---:|---:|---:|---:|']
        for g,m in mm['groups'].items():
            lines.append(f'|{g}|{round(m["accuracy"]*n)}/{n}|{round(m["frames"]["body"]["accuracy"]*pairs)}/{pairs}|{round(m["frames"]["screen"]["accuracy"]*pairs)}/{pairs}|{round(m["pair_accuracy"]*pairs)}/{pairs}|{m["status_counts"].get("format_failure",0)}|')
        lines+=['','|比较|纠错|致错|净变化pp|95%区间pp|','|---|---:|---:|---:|---|']
        for k,c in mm['comparisons'].items():
            lines.append(f'|{k}|{c["wrong_to_right"]}|{c["right_to_wrong"]}|{100*c["net_accuracy_change"]:.3f}|{[round(100*v,3) for v in c["net_change_ci95"]]}|')
        lines += ['',f'自动工具状态：{mm["tools"]["status_counts"]}；screen计算器审核框点{mm["calculators"]["reviewed_correct"]}/{pairs}，自动{mm["calculators"]["automatic_correct"]}/{pairs}。','']
    lines+=['旧32对结果原样复用；新增48对在协议冻结后运行。按source_group进行2000次bootstrap，未经多重比较校正。工具加回答成本不含初始化、渲染和排队。数据仍存在历史来源暴露，evidence_verified=false。','']
    (output/'report_zh.md').write_text('\n'.join(lines))

    return metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();m=build(args.run,args.out)
    print(json.dumps({g:round(v['accuracy']*96) for g,v in m['groups'].items()},indent=2))
