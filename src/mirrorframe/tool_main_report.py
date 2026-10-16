"""Score genuine tool-main outputs and create a local Chinese review artifact.

Called by tool_main report after inference. Joins accepted gold only for scoring;
outputs metrics, raw-linked per-question HTML, and a reproducible compact audit.
"""
from collections import Counter,defaultdict
import hashlib
import html
import json
from pathlib import Path
import numpy as np
from .tool_main import OUT,SOURCE,SEED,load,data,gold,legacy_tools,oldpath
from .io import read_jsonl,write_json,sha256
from .input_variants import parse

def counts(rows,records):
    ids={r['sample_id']:r for r in records};pairs=defaultdict(list);correct=Counter();n=Counter()
    for r in rows:
        p=ids[r['sample_id']];ans,reason=parse(p['raw']['text'],'CT')
        if (ans,reason)!=(p['semantic_answer'],p['reason']):raise ValueError('cached parse differs')
        ok=ans==r['semantic_answer'];pairs[r['source_group']].append(ok)
        for key in ('all',r['frame'],r['frame']+'_'+r['semantic_answer']):n[key]+=1;correct[key]+=int(ok)
    if any(len(v)!=2 for v in pairs.values()):raise ValueError('incomplete source pairs')
    return dict(questions=len(rows),pairs=len(pairs),pair_correct=sum(all(v) for v in pairs.values()),correct=dict(correct),denominators=dict(n),accuracy={k:correct[k]/n[k] for k in n},format_failures=sum(ids[r['sample_id']]['reason'] is not None for r in rows),generated_tokens=sum(ids[r['sample_id']]['raw']['generated_tokens'] for r in rows),input_tokens=sum(ids[r['sample_id']]['raw']['input_tokens'] for r in rows),visual_tokens=sum(ids[r['sample_id']]['raw']['visual_tokens'] or 0 for r in rows),inference_component_seconds=sum(ids[r['sample_id']]['raw']['elapsed_seconds'] for r in rows),inference_component_p50_p95_seconds=np.quantile([ids[r['sample_id']]['raw']['elapsed_seconds'] for r in rows],[.5,.95]).tolist())

def compare(rows,a,b):
    ai={r['sample_id']:r for r in a};bi={r['sample_id']:r for r in b};sources=defaultdict(list);transition=Counter();by_frame={f:Counter() for f in ('body','screen')}
    for r in rows:
        ac=ai[r['sample_id']]['semantic_answer']==r['semantic_answer'];bc=bi[r['sample_id']]['semantic_answer']==r['semantic_answer']
        key=('right' if ac else 'wrong')+'_to_'+('right' if bc else 'wrong');transition[key]+=1;by_frame[r['frame']][key]+=1;sources[r['source_group']].append((ac,bc))
    values=list(sources.values());single=np.array([np.mean([int(b)-int(a) for a,b in v]) for v in values]);paired=np.array([int(all(b for a,b in v))-int(all(a for a,b in v)) for v in values]);rng=np.random.default_rng(SEED);draw=rng.integers(0,len(values),(2000,len(values)))
    return dict(transitions=dict(transition),by_frame={k:dict(v) for k,v in by_frame.items()},single_delta=float(single.mean()),single_ci95=np.quantile(single[draw].mean(axis=1),[.025,.975]).tolist(),pair_delta=float(paired.mean()),pair_ci95=np.quantile(paired[draw].mean(axis=1),[.025,.975]).tolist(),bootstrap_unit='source_group',bootstrap_replicates=2000,seed=SEED)

def report():
    inputs=data();accepted={r['sample_id']:r for r in gold()};newtools={r['sample_id']:r for r in read_jsonl(OUT/'tools.jsonl')};oldtools=legacy_tools();results={};records={}
    for split in ('calibration','dev'):
        records[split]={g:read_jsonl(OUT/f'{split}_{g}.jsonl') for g in ('C0','OLD_CT','NEW_CT')}
        expected={sid for sid,item in inputs.items() if (item['split']=='calibration')==(split=='calibration')}
        for g,rr in records[split].items():
            if len(rr)!=len(expected) or {r['sample_id'] for r in rr}!=expected:raise ValueError('duplicate/missing predictions')
            for r in rr:
                actual_path=oldpath(r['image_path']) if r.get('reused_from') else Path(r['image_path'])
                if sha256(actual_path)!=r['image_sha256']:raise ValueError('prediction image changed')
        subsets=[split] if split=='calibration' else ['dev','dev_old','dev_new']
        for subset in subsets:
            rows=[accepted[sid] for sid in sorted(expected) if subset in ('calibration','dev') or inputs[sid]['split']==subset]
            metrics={g:counts(rows,rr) for g,rr in records[split].items()};comparisons={a+'_to_'+b:compare(rows,records[split][a],records[split][b]) for a,b in [('C0','OLD_CT'),('C0','NEW_CT'),('OLD_CT','NEW_CT')]}
            tools={}
            for label,tt in [('OLD_CT',oldtools),('NEW_CT',newtools)]:
                chosen=[tt[r['sample_id']] for r in rows]
                tools[label]=dict(status=dict(Counter(r['status'] for r in chosen)),query_status=dict(Counter(r.get('query_trace',{}).get('status','legacy_not_traced') for r in chosen)),errors=dict(Counter(r.get('error','') for r in chosen if r['status']!='ok')),per_question_replay_calls=sum(r['tool_calls'] for r in chosen),per_question_replay_seconds=sum(r['elapsed_seconds'] for r in chosen),actual_new_calls=sum(r.get('actual_calls',0) for r in chosen),actual_new_seconds=sum(r.get('actual_seconds',0) for r in chosen))
            cells=defaultdict(list)
            for row in rows:
                sid=row['sample_id'];cells['old_'+oldtools[sid]['status']+'__new_'+newtools[sid]['status']].append(row)
            cell_results={}
            for name,cell in cells.items():
                cell_results[name]=dict(questions=len(cell),correct={g:sum(next(p for p in records[split][g] if p['sample_id']==r['sample_id'])['semantic_answer']==r['semantic_answer'] for r in cell) for g in records[split]})
            results[subset]=dict(metrics=metrics,comparisons=comparisons,tools=tools,availability_cells=cell_results)
    write_json(OUT/'metrics.json',results)
    # Lightweight static HTML: thumbnails are self-contained artifacts; raw JSON remains linked.
    from PIL import Image
    viewdir=OUT/'review_images';viewdir.mkdir(exist_ok=True)
    image_cache={}
    def thumb(path):
        path=str(path)
        if path not in image_cache:
            name=hashlib.sha256(path.encode()).hexdigest()[:20]+'.jpg'
            with Image.open(path) as im:im.convert('RGB').resize((min(im.width,700),max(1,round(im.height*min(im.width,700)/im.width)))).save(viewdir/name,quality=85)
            image_cache[path]='review_images/'+name
        return image_cache[path]
    cards=[]
    for split,groups in records.items():
        indexed={g:{r['sample_id']:r for r in rr} for g,rr in groups.items()}
        for sid,item in sorted(inputs.items()):
            if sid not in indexed['C0']:continue
            row=accepted[sid];correct={g:indexed[g][sid]['semantic_answer']==row['semantic_answer'] for g in groups};change='improved' if correct['NEW_CT'] and not correct['C0'] else 'worsened' if correct['C0'] and not correct['NEW_CT'] else 'same'
            imgs=''.join('<figure><figcaption>'+label+'</figcaption><img loading="lazy" src="'+thumb(path)+'"></figure>' for label,path in [('原图',item['image']),('旧工具',oldtools[sid]['view_path']),('新工具',newtools[sid]['view_path'])])
            predictions=' '.join(g+': '+str(indexed[g][sid]['semantic_answer'])+(' ✓' if correct[g] else ' ✗') for g in groups)
            trace=html.escape(json.dumps(newtools[sid]['query_trace'],ensure_ascii=False,indent=2))
            cards.append(f'<article data-change="{change}" data-split="{item["split"]}"><h3>{html.escape(sid)} · {item["split"]}</h3><p>{html.escape(item["question"])}</p><p>接受标签：{row["semantic_answer"]}；{predictions}</p><div class="imgs">{imgs}</div><details><summary>查询、警告与真实输出</summary><pre>{trace}</pre><pre>{html.escape(json.dumps({g:indexed[g][sid]["raw"] for g in groups},ensure_ascii=False,indent=2))}</pre></details></article>')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>工具主干实验</title><style>body{font-family:sans-serif;margin:24px}article{border-top:1px solid #bbb;padding:12px}.imgs{display:flex;gap:12px}figure{width:32%;margin:0}img{max-width:100%;max-height:400px}pre{white-space:pre-wrap}select{padding:8px}</style><h1>查询修复主干实验</h1><p>现有数据开发结果；沿用已接受辅助标注及原始来源，40图诊断为助手审查；非独立final。图为便于查看的缩略图；模型实际输入哈希在JSONL。</p><a href="metrics.json">完整指标</a> <select id="change"><option value="all">全部变化</option><option value="improved">相对C0改善</option><option value="worsened">相对C0退化</option><option value="same">其余</option></select><select id="split"><option value="all">全部集合</option><option>calibration</option><option>dev_old</option><option>dev_new</option></select><p id="count"></p>'''+''.join(cards)+'''<script>function filter(){let n=0;document.querySelectorAll('article').forEach(x=>{let yes=(change.value==='all'||x.dataset.change===change.value)&&(split.value==='all'||x.dataset.split===split.value);x.hidden=!yes;if(yes)n++});document.getElementById('count').textContent=n+' 题'}document.querySelectorAll('select').forEach(x=>x.onchange=filter);filter()</script></html>'''
    (OUT/'index.html').write_text(page)
    write_json(OUT/'report_audit.json',dict(status='complete',records=918,images=len(image_cache),raw_sha256={p.name:sha256(p) for p in OUT.glob('*.jsonl')},metrics_sha256=sha256(OUT/'metrics.json'),report_source_sha256=sha256(__file__),scope='Metrics reparse raw; full denominator; same-corpus exploratory evidence',evidence_verified=False))
    print(json.dumps(results['dev'],ensure_ascii=False,indent=2))
