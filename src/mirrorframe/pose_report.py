"""Audit and report the frozen richer-pose controlled experiment.

Usage: python -m mirrorframe.pose_report --run RUN --out NEW_DIR.
Inputs frozen pose protocol, exact predictions and separate accepted dev labels;
outputs recomputable strict/sensitivity metrics, compact raw records and HTML
showing every actual input. Does not modify labels or repair primary answers.
"""
import argparse
import html
import json
import os
from pathlib import Path
from .io import read_jsonl, write_json, write_jsonl, sha256
from .paired_diagnostic import DATA, select, parse
from .paired_report import unique, score, transitions
from .overlay_report import pair_transition, sensitivity_answer
from .pose_diagnostic import ROOT, GROUPS, COMPARISONS, verify, model_input, prompt


def load(run):
    verify()
    run=Path(run)
    protocol=json.loads((ROOT/'protocol.json').read_text())
    config=json.loads((run/'config.json').read_text())
    if config['protocol']!=protocol or config['protocol_sha256']!=sha256(ROOT/'protocol.json'):
        raise ValueError('wrong protocol')
    if config.get('execution_backend')=='cpu':
        fallback=json.loads((ROOT/'cpu_protocol.json').read_text())
        if config['cpu_protocol']!=fallback or config['cpu_protocol_sha256']!=sha256(ROOT/'cpu_protocol.json'):
            raise ValueError('CPU registration differs')
        if sha256(run/'source_snapshot'/'pose_cpu.py')!=fallback['runner_sha256']:
            raise ValueError('CPU runner snapshot differs')
    if json.loads((run/'status.json').read_text())!=dict(status='complete',smoke_records=4*len(GROUPS),dev_records=64*len(GROUPS)):
        raise ValueError('incomplete run')
    for name,digest in protocol['source_sha256'].items():
        if sha256(run/'source_snapshot'/name)!=digest: raise ValueError('snapshot differs')
    inputs=json.loads((ROOT/'inputs.json').read_text())['samples']
    records={}
    for split in ('smoke','dev'):
        gold=select(read_jsonl(DATA),split)
        records[split]={}
        for group,spec in GROUPS.items():
            predictions=read_jsonl(run/f'{split}_{group}.jsonl')
            indexed=unique(predictions)
            if set(indexed)!={r['sample_id'] for r in gold}: raise ValueError('prediction ID mismatch')
            for row in gold:
                sid=row['sample_id']; pred=indexed[sid]
                if pred['group']!=group or pred['model_input']!=model_input(row,group): raise ValueError('input whitelist mismatch')
                if pred['prompt_sha256']!=inputs[sid]['groups'][group]['prompt_sha256']: raise ValueError('prompt mismatch')
                if pred['image_sha256']!=inputs[sid]['images'][spec['image']]['sha256']: raise ValueError('image mismatch')
                answer,reason=parse(pred.get('raw',{}).get('text',''))
                if not str(pred.get('reason','')).startswith('inference_failure:') and (answer!=pred['semantic_answer'] or reason!=pred['reason']):
                    raise ValueError('cached parsing differs')
                if split=='smoke' and str(pred.get('reason','')).startswith('inference_failure:'): raise ValueError('failed smoke')
                if pred.get('raw',{}).get('generated_tokens',0)>protocol['max_new_tokens']: raise ValueError('budget exceeded')
            records[split][group]=predictions
    return records,config


def calculate(gold,records):
    metrics,details={},{}
    for group,pred in records.items(): metrics[group],details[group]=score(gold,pred)
    comparisons={}
    for a,b in COMPARISONS:
        result=transitions(gold,details[a],details[b])
        result['pairs']=pair_transition(gold,details[a],details[b])
        result['frames']={f:transitions([r for r in gold if r['frame']==f],details[a],details[b]) for f in ('body','screen')}
        comparisons[a+'_'+b]=result
    sensitivity={}
    for g,pred in records.items():
        indexed=unique(pred)
        values={r['sample_id']:sensitivity_answer(indexed[r['sample_id']].get('raw',{}).get('text',''))==r['semantic_answer'] for r in gold}
        pairs={r['pair_id'] for r in gold}
        sensitivity[g]=dict(correct=sum(values.values()),
            body_correct=sum(values[r['sample_id']] for r in gold if r['frame']=='body'),
            screen_correct=sum(values[r['sample_id']] for r in gold if r['frame']=='screen'),
            pairs_correct=sum(all(values[r['sample_id']] for r in gold if r['pair_id']==p) for p in pairs),
            rule='Only remove an exact outer json Markdown fence; primary raw/score unchanged')
    ranking={}
    for population in ('anonymous','identity_oracle'):
        groups=[g for g in GROUPS if (g in ('I','IN'))==(population=='identity_oracle')]
        ranking[population]={criterion:sorted(groups,key=lambda g:(-metrics[g][criterion],g)) for criterion in ('accuracy','pair_accuracy')}
    return dict(groups=metrics,comparisons=comparisons,format_sensitivity=sensitivity,ranking=ranking,
                evidence_verified=False,scope='Exploratory 32-source dev; unadjusted intervals; no independent final or automatic-tool claim'),details


def audit(gold,records):
    indexed={g:unique(r) for g,r in records.items()}
    mismatches=[]
    for row in gold:
        sid=row['sample_id']
        visual={indexed[g][sid].get('raw',{}).get('visual_tokens') for g in GROUPS}
        if len(visual)!=1 or None in visual: mismatches.append(sid)
        for groups in (('C','P','S','F','G','I'),('N','GN')):
            if len({indexed[g][sid]['raw']['input_tokens'] for g in groups})!=1: raise ValueError('same prompt token budgets differ')
    if mismatches: raise ValueError('visual budgets differ')
    historical={}
    for g in ('A','VD'):
        old=unique(read_jsonl(Path('artifacts/overlay_diagnostic_v1/results')/f'predictions_{g}.jsonl'))
        changed=[sid for sid in indexed[g] if indexed[g][sid]['raw']['text']!=old[sid]['raw']['text']]
        historical[g]=dict(changed_raw_output_count=len(changed),sample_ids=changed)
    return dict(equal_visual_tokens_all_questions=True,identical_prompt_token_controls=True,historical_reproduction=historical)


def review(output,gold,records,details):
    inputs=json.loads((ROOT/'inputs.json').read_text())['samples']
    preds={g:unique(v) for g,v in records.items()}; scored={g:unique(v) for g,v in details.items()}
    esc=html.escape
    cards=[]
    for row in gold:
        sid=row['sample_id']; figures=[]
        for variant,spec in inputs[sid]['images'].items():
            path=os.path.relpath(spec['path'],output)
            figures.append(f'<figure><figcaption>{variant}</figcaption><img loading="lazy" src="{esc(path)}"></figure>')
        lines=[]
        for g,spec in GROUPS.items():
            result=scored[g][sid]; raw=preds[g][sid]['raw'].get('text','')
            lines.append(f'<tr><td>{g}：{esc(spec["label"])}</td><td>{spec["image"]}</td><td>{result["correct"]}</td><td>{esc(result["status"])}</td><td><pre>{esc(raw)}</pre><details><summary>实际文字输入</summary><pre>{esc(prompt(row,g))}</pre></details></td></tr>')
        cards.append(f'<article data-frame="{row["frame"]}"><h2>{esc(sid)}</h2><p>{esc(row["question"])}</p><p>审核答案：{row["semantic_answer"]}；{row["frame"]}；evidence_verified=false</p><div class="views">'+''.join(figures)+'</div><table><tr><th>条件</th><th>实际图像</th><th>正确</th><th>状态</th><th>原始输出</th></tr>'+''.join(lines)+'</table></article>')
    text='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>关键点与骨架对照核验</title>
<style>body{font-family:Arial,"WenQuanYi Micro Hei",sans-serif;max-width:1450px;margin:auto;padding:20px}article{border-top:3px solid #aaa;margin-top:35px} .views{display:flex;overflow:auto}figure{margin:8px;flex:0 0 640px}img{width:640px;max-width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:5px;text-align:left}pre{white-space:pre-wrap}button{margin:8px;padding:8px}</style>
<h1>关键点与骨架 11 组开发对照</h1><p>只读核验；PNG 是实际模型输入。N使用原图和数值；GN与G共图；IN与I共图。I/IN包含审核身体左右身份，单独解释。</p>
<button onclick="filter('all')">全部</button><button onclick="filter('body')">body</button><button onclick="filter('screen')">screen</button><span id="count"></span>
'''+''.join(cards)+'''<script>function filter(f){let n=0;document.querySelectorAll('article').forEach(x=>{x.hidden=f!='all'&&x.dataset.frame!=f;if(!x.hidden)n++});document.getElementById('count').textContent=n+'题'}filter('all')</script></html>'''
    (output/'review.html').write_text(text)


def build(run,output):
    output=Path(output)
    records,config=load(run)
    gold=select(read_jsonl(DATA),'dev')
    metrics,details=calculate(gold,records['dev'])
    audited=audit(gold,records['dev'])
    output.mkdir(parents=True,exist_ok=False)
    for split,groups in records.items():
        for g,pred in groups.items(): write_jsonl(output/f'{split}_{g}.jsonl',pred)
    write_json(output/'metrics.json',metrics);write_json(output/'audit.json',audited)
    write_json(output/'run_index.json',dict(run=str(run),config=config,
        raw_sha256={f'{s}_{g}.jsonl':sha256(Path(run)/f'{s}_{g}.jsonl') for s in records for g in GROUPS},
        full_run_in_git=False,images_in_git=False))
    review(output,gold,records['dev'],details)
    lines=['# 关键点与骨架对照实测结果','',
        '用途：核查11组固定输入开发对照。使用：配合metrics.json、原始输出和review.html复算；不是独立final。','',
        '|组|输入|总正确/64|body/32|screen/32|配对/32|格式失败|',
        '|---|---|---:|---:|---:|---:|---:|']
    for g,spec in GROUPS.items():
        m=metrics['groups'][g]
        lines.append(f'|{g}|{spec["label"]}|{round(m["accuracy"]*64)}|{round(m["frames"]["body"]["accuracy"]*32)}|{round(m["frames"]["screen"]["accuracy"]*32)}|{round(m["pair_accuracy"]*32)}|{m["status_counts"].get("format_failure",0)}|')
    lines+=['','## 预登记比较','','|比较|纠错|致错|单题变化pp|95%区间pp|配对变化pp|','|---|---:|---:|---:|---|---:|']
    for key,c in metrics['comparisons'].items():
        lines.append(f'|{key}|{c["wrong_to_right"]}|{c["right_to_wrong"]}|{100*c["net_accuracy_change"]:.3f}|{[round(100*x,3) for x in c["net_change_ci95"]]}|{100*c["pairs"]["net_accuracy_change"]:.3f}|')
    lines+=['','审核左右身份I/IN单独排名。所有比较共享同一模型、同一64题、单图和视觉token预算；数值条件文本token更多，成本见metrics。区间按source_group进行2000次bootstrap，未作多重比较校正。',
        '本数据已多次开发暴露；观察由机器辅助单人审核提供，evidence_verified=false。未训练、未调用真实自动姿态工具，不能据此证明动态工具选择有效。',
        '严格JSON主评分保留格式失败；仅剥除精确外层json围栏的补充计数见format_sensitivity，不能替换主结果。','']
    (output/'report_zh.md').write_text('\n'.join(lines))
    return metrics, audited


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();metrics,audited=build(Path(args.run),Path(args.out))
    print(json.dumps(dict(ranking=metrics['ranking'],audit=audited),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
