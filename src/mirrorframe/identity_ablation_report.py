"""Audit raw original-image ablation outputs and render a compact review package.

Usage: python -m mirrorframe.identity_ablation_report. Inputs are completed frozen
BASE/A/G/I runs and accepted gold; outputs metrics, compact raw, HTML and manifest.
"""
import base64
import html
import io
import json
from collections import Counter
from pathlib import Path

from .identity_ablation import ROOT, partition, verify
from .io import read_jsonl, write_jsonl, write_json, sha256
from .paired_diagnostic import parse
from .paired_report import score, transitions, unique
from .overlay_report import pair_transition


def report():
    protocol=verify();out=ROOT/'results'
    if out.exists():raise FileExistsError('preserve existing report')
    out.mkdir()
    inputs=unique(read_jsonl(ROOT/'eval_inputs.jsonl'));sets=partition();sets['dev']=sets['dev_old']+sets['dev_new']
    groups=['BASE','A','G','I'];pred={};runs={};training={};initial=set();order=None
    for group in groups:
        index=json.loads((ROOT/f'evaluation_{group}.json').read_text());run=Path(index['path'])
        if index['status']!='complete' or index['records']!=306 or sha256(run/'predictions.jsonl')!=index['raw_sha256']:
            raise ValueError('incomplete or changed evaluation')
        config=json.loads((run/'config.json').read_text())
        if config['protocol_sha256']!=sha256(ROOT/'protocol.json'):raise ValueError('evaluation protocol differs')
        rows=read_jsonl(run/'predictions.jsonl');by_id=unique(rows)
        if set(by_id)!=set(inputs):raise ValueError('prediction coverage')
        for sid,p in by_id.items():
            item=inputs[sid]
            if p['model_input']!=dict(question=item['question'],observations={}):raise ValueError('input leak')
            for key in ('image_sha256','prompt_sha256'):
                if p[key]!=item[key]:raise ValueError('input differs')
            if (p['semantic_answer'],p['reason'])!=parse(p['raw']['text']):raise ValueError('raw parse mismatch')
            if p['raw']['generated_tokens']>256:raise ValueError('output budget')
        pred[group]=by_id;runs[group]=dict(path=str(run),config=config,raw_sha256=index['raw_sha256'])
        write_jsonl(out/f'predictions_{group}.jsonl',rows)
        if group!='BASE':
            tr=json.loads((ROOT/f'training_{group}.json').read_text());steps=read_jsonl(Path(tr['path'])/'steps.jsonl')
            if tr['status']!='training_complete' or len(steps)!=1280 or steps[-1]['optimizer_step']!=160:raise ValueError('training incomplete')
            if tr['initial_trainable_sha256']==tr['final_trainable_sha256']:raise ValueError('no update')
            initial.add(tr['initial_trainable_sha256'])
            cur=[(r['sample_id'],r['slot']) for r in steps]
            if order is not None and order!=cur:raise ValueError('training order differs')
            order=cur
            for file,digest in tr['adapter_sha256'].items():
                if sha256(Path(tr['path'])/file)!=digest:raise ValueError('adapter hash')
            for key in ('supervised_tokens','input_tokens','visual_tokens'):
                if sum(r[key] for r in steps)!=tr[key]:raise ValueError('training cost sum')
            training[group]=tr
            write_jsonl(out/f'training_steps_{group}.jsonl',steps)
    if len(initial)!=1:raise ValueError('initializations differ')
    for sid in inputs:
        for key in ('input_tokens','visual_tokens'):
            if len({pred[g][sid]['raw'][key] for g in groups})!=1:raise ValueError('evaluation token inputs differ')
    metrics={};comparisons={};counts={}
    for split in ('calibration','dev_old','dev_new','dev'):
        gold=sets[split];metrics[split]={};details={};comparisons[split]={};counts[split]={}
        for g in groups:
            rows=[pred[g][r['sample_id']] for r in gold]
            m,d=score(gold,rows);details[g]=d
            m['correct']=sum(r['correct'] for r in d);m['pair_correct']=round(m['pair_accuracy']*m['pair_n'])
            m['body_recall']={side:dict(n=sum(r['frame']=='body' and r['semantic_answer']==side for r in gold),
                correct=sum(r['frame']=='body' and r['semantic_answer']==side and pred[g][r['sample_id']]['semantic_answer']==side for r in gold)) for side in ('left','right')}
            for v in m['body_recall'].values():v['recall']=v['correct']/v['n'] if v['n'] else None
            metrics[split][g]=m;counts[split][g]=dict(correct=m['correct'],pairs=m['pair_correct'],n=len(gold))
        for a,b in [('BASE','A'),('A','G'),('G','I')]:
            comparisons[split][a+'__'+b]=dict(**transitions(gold,details[a],details[b]),pairs=pair_transition(gold,details[a],details[b]),
                frames={f:transitions([r for r in gold if r['frame']==f],details[a],details[b]) for f in ('body','screen')})
    result=dict(groups=metrics,comparisons=comparisons,training=training,evidence_verified=False,scope=protocol['scope'])
    write_json(out/'metrics.json',result)
    write_json(out/'verification.json',dict(status='passed',checks=['complete raw coverage','strict reparse','same input/prompt/tokens',
        'fresh same-seed identical initial LoRA hashes','1280 microsteps/160 updates','same sample-slot order','weight update and final adapter hashes','independent integer counts'],counts=counts))
    write_json(out/'run_index.json',dict(evaluation=runs,training=training,protocol_sha256=sha256(ROOT/'protocol.json'),full_runs_and_weights_in_git=False))
    cards=[]
    for row in sets['calibration']+sets['dev']:
        sid=row['sample_id'];item=inputs[sid];outcomes={g:pred[g][sid]['semantic_answer']==row['semantic_answer'] for g in groups}
        change='improve' if outcomes['I'] and not outcomes['G'] else 'harm' if outcomes['G'] and not outcomes['I'] else 'same'
        from PIL import Image
        with Image.open(item['image']) as original:
            thumb=original.convert('RGB');thumb.thumbnail((640,480));buffer=io.BytesIO();thumb.save(buffer,format='JPEG',quality=75)
        mime='image/jpeg';encoded=base64.b64encode(buffer.getvalue()).decode()
        cells=''.join('<td>'+html.escape(g)+': '+html.escape(str(pred[g][sid]['semantic_answer']))+(' ✓' if outcomes[g] else ' ✗')+'<details><summary>raw</summary><pre>'+html.escape(pred[g][sid]['raw']['text'])+'</pre></details></td>' for g in groups)
        cards.append(f'<article data-change="{change}" data-split="{item["split"]}"><h3>{html.escape(sid)} · {item["split"]}</h3><p>{html.escape(row["question"])}；标签：{row["semantic_answer"]}</p><img loading="lazy" src="data:{mime};base64,{encoded}"><table><tr>{cells}</tr></table></article>')
    page='''<!doctype html><meta charset="utf-8"><title>身份监督消融</title><style>body{font:16px sans-serif;max-width:1100px;margin:24px auto}img{max-width:420px;max-height:340px}article{border-top:1px solid #ccc;padding:12px}td{vertical-align:top;width:25%;padding:8px}pre{white-space:pre-wrap}button{margin:6px}</style><h1>原图身份监督消融</h1><p>现有语料单种子开发结果；辅助标签，evidence_verified=false。筛选指 G→I 变化。</p><button onclick="filter('all')">全部</button><button onclick="filter('improve')">改善</button><button onclick="filter('harm')">退化</button><button onclick="filter('same')">不变</button>'''+''.join(cards)+'''<script>function filter(v){document.querySelectorAll('article').forEach(e=>e.hidden=v!=='all'&&e.dataset.change!==v)}</script>'''
    (out/'review.html').write_text(page)
    write_json(out/'artifact_manifest.json',dict(files={str(p):sha256(p) for p in sorted(out.glob('*')) if p.is_file()},
        regeneration='python -m mirrorframe.identity_ablation_report; original raw and adapters preserved in task NAS runs'))
    print(json.dumps(counts,ensure_ascii=False))

if __name__=='__main__':report()
