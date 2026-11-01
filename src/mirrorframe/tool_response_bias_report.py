"""Score response-bias raw and render a static per-question review page.

Usage: python -m mirrorframe.tool_response_bias_report RUN. Reads frozen labels
only offline; writes metrics, group bootstrap intervals, transitions and HTML.
"""
import json
import random
import html
from pathlib import Path
from collections import Counter,defaultdict
from .io import read_jsonl,write_json,write_jsonl,sha256
from .tool_response_bias_v1 import ART,CONDITIONS,history
from .visual_agent_dialogue import answer


def metrics(items,rows,labels,anchor=None):
    correct={r['question_id']:answer(rows[r['question_id']]['raw']['text'])[0]==labels[r['question_id']]['semantic_answer'] and answer(rows[r['question_id']]['raw']['text'])[1] is None for r in items}
    groups=defaultdict(list)
    for r in items:groups[r['source_group']].append(r['question_id'])
    pairs=[ids for ids in groups.values() if len(ids)==2]
    preds=Counter(answer(rows[r['question_id']]['raw']['text'])[0] or 'format_failure' for r in items)
    anchor_correct={r['question_id']:answer(anchor[r['question_id']]['raw']['text'])[0]==labels[r['question_id']]['semantic_answer'] and answer(anchor[r['question_id']]['raw']['text'])[1] is None for r in items} if anchor else correct
    return dict(n=len(items),corrections_vs_D=sum(v and not anchor_correct[q] for q,v in correct.items()),harms_vs_D=sum(not v and anchor_correct[q] for q,v in correct.items()),correct=sum(correct.values()),accuracy=sum(correct.values())/len(items) if items else None,
        pairs=len(pairs),both_correct=sum(all(correct[q] for q in ids) for ids in pairs),
        pair_accuracy=sum(all(correct[q] for q in ids) for ids in pairs)/len(pairs) if pairs else None,
        predictions=dict(preds),format_failures=sum(answer(rows[r['question_id']]['raw']['text'])[1] is not None for r in items),
        body_recall={side:dict(n=sum(r['frame']=='body' and labels[r['question_id']]['semantic_answer']==side for r in items),
            correct=sum(correct[r['question_id']] for r in items if r['frame']=='body' and labels[r['question_id']]['semantic_answer']==side)) for side in ('left','right')},
        logical_cost={key:sum(rows[r['question_id']]['raw'][key] for r in items) for key in ('input_tokens','generated_tokens','visual_tokens','elapsed_seconds','generation_seconds')},
        actual_preprocessing_seconds=sum(rows[r['question_id']]['raw']['elapsed_seconds']-rows[r['question_id']]['raw']['generation_seconds'] for r in items if rows[r['question_id']]['reuse_of'] is None),
        actual_generation_calls=sum(rows[r['question_id']]['reuse_of'] is None for r in items),
        actual_generation_cost={key:sum(rows[r['question_id']]['raw'][key] for r in items if rows[r['question_id']]['reuse_of'] is None) for key in ('input_tokens','generated_tokens','visual_tokens','elapsed_seconds','generation_seconds')})


def bootstrap(items,a,b,labels,replicates=2000):
    groups=defaultdict(list)
    for r in items:groups[r['source_group']].append(r['question_id'])
    vals=[]
    for ids in groups.values():
        da=[int(answer(a[q]['raw']['text'])[0]==labels[q]['semantic_answer'] and answer(a[q]['raw']['text'])[1] is None) for q in ids]
        db=[int(answer(b[q]['raw']['text'])[0]==labels[q]['semantic_answer'] and answer(b[q]['raw']['text'])[1] is None) for q in ids]
        vals.append((sum(da)-sum(db),len(ids),int(all(da))-int(all(db)),len(ids)==2))
    if not vals:return None
    rng=random.Random(20260920);single=[];paired=[]
    for _ in range(replicates):
        sample=[rng.choice(vals) for _ in vals]
        single.append(sum(v[0] for v in sample)/sum(v[1] for v in sample))
        full=[v for v in sample if v[3]]
        if full:paired.append(sum(v[2] for v in full)/len(full))
    def interval(v):
        if not v:return None
        v=sorted(v);return [v[int(.025*(len(v)-1))],v[int(.975*(len(v)-1))]]
    return dict(unit='source_group',seed=20260920,replicates=replicates,accuracy_delta=sum(v[0] for v in vals)/sum(v[1] for v in vals),
                accuracy_ci95=interval(single),pair_delta=sum(v[2] for v in vals if v[3])/sum(v[3] for v in vals) if any(v[3] for v in vals) else None,pair_ci95=interval(paired))


def report(run):
    run=Path(run);out=ART/'results';out.mkdir(exist_ok=True)
    status=json.loads((run/'status.json').read_text())
    if status['status']!='complete':raise ValueError('incomplete run')
    items=read_jsonl(ART/'selection.jsonl');labels={r['question_id']:r for r in read_jsonl(ART/'labels.jsonl')}
    raw=read_jsonl(run/'raw.jsonl');cells={c:{} for c in CONDITIONS}
    for r in raw:
        if r['question_id'] in cells[r['condition']]:raise ValueError('duplicate')
        cells[r['condition']][r['question_id']]=r
    if len(raw)!=640 or any(len(v)!=128 for v in cells.values()):raise ValueError('denominator')
    scopes={'all':items}
    for key,values in [('frame',('body','screen')),('gold',('left','right')),('status',('ok','unavailable'))]:
        for v in values:
            scopes[key+'/'+v]=[r for r in items if (r['frame'] if key=='frame' else labels[r['question_id']]['semantic_answer'] if key=='gold' else cells['T-old'][r['question_id']]['tool']['status'])==v]
    # Full crossed single-question strata are retained even with no complete pairs.
    for f in ('body','screen'):
        for g in ('left','right'):
            for s in ('ok','unavailable'):
                scopes[f+'/'+g+'/'+s]=[r for r in items if r['frame']==f and labels[r['question_id']]['semantic_answer']==g and cells['T-old'][r['question_id']]['tool']['status']==s]
    results={scope:{c:metrics(rows,cells[c],labels,cells['D']) for c in CONDITIONS} for scope,rows in scopes.items()}
    comparisons={}
    for a,b in [('T-neutral','T-old'),('O-neutral','O-old'),('T-old','O-old'),('T-neutral','O-neutral')]:
        comparisons[a+' minus '+b]={s:bootstrap(rows,cells[a],cells[b],labels) for s,rows in scopes.items()}
    transitions=[]
    for item in items:
        q=item['question_id'];gold=labels[q]['semantic_answer'];d=answer(cells['D'][q]['raw']['text'])[0]
        row=dict(question_id=q,source_group=item['source_group'],frame=item['frame'],gold=gold,tool_status=cells['T-old'][q]['tool']['status'],direct=d)
        for c in CONDITIONS:
            pred,error=answer(cells[c][q]['raw']['text']);row[c]=dict(prediction=pred,format_error=error,correct=pred==gold and error is None,
                correction=d!=gold and pred==gold and error is None,harm=d==gold and (pred!=gold or error is not None))
        transitions.append(row)
    write_json(out/'metrics.json',dict(scopes=results,comparisons=comparisons,run=str(run),raw_sha256=sha256(run/'raw.jsonl')))
    write_jsonl(out/'transitions.jsonl',transitions)
    cards=[]
    def img(path,label):
        import os
        return '<figure><figcaption>'+label+'</figcaption><img loading="lazy" src="'+html.escape(os.path.relpath(path,out))+'"></figure>'
    for item in items:
        q=item['question_id'];r=cells['T-old'][q];control=cells['O-old'][q]['control']
        pictures=img(item['image'],'原图')
        if r['tool']['status']=='ok':pictures+=img(r['tool']['view_path'],'实际V3')+img(control['path'],'人工控制图（非工具产物）')
        panels=''.join('<details><summary>'+c+'：'+html.escape(str(answer(cells[c][q]['raw']['text'])[0]))+'</summary><pre>'+html.escape(cells[c][q]['raw']['text'])+'</pre></details>' for c in CONDITIONS)
        cards.append('<article><h2>'+html.escape(q)+'</h2><p>'+html.escape(item['question'])+' gold='+labels[q]['semantic_answer']+'；tool='+r['tool']['status']+'</p><div class="images">'+pictures+'</div>'+panels+'</article>')
    (out/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>工具后左右偏移逐题核查</title><style>body{font:16px sans-serif;margin:24px}article{border-bottom:1px solid #aaa;padding:16px}.images{display:flex}figure{width:30%;margin:8px}img{max-width:100%;max-height:360px}pre{white-space:pre-wrap}</style><h1>128题五条件核查</h1><p>训练集开发诊断；evidence_verified=false。人工控制图不是真实工具输出。</p>'+''.join(cards))
    return results['all']

if __name__=='__main__':
    import sys
    print(json.dumps(report(sys.argv[1]),ensure_ascii=False,indent=2))
