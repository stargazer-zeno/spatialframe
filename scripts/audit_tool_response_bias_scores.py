"""Independently reparse raw JSON and recompute integer response-bias scores.

Usage: PYTHONPATH=src python scripts/audit_tool_response_bias_scores.py RUN.
Does not import the reporting scorer; compares all published strata and transitions.
"""
import json
import sys
from pathlib import Path
from collections import Counter,defaultdict
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.tool_response_bias_v1 import ART,CONDITIONS


def parse(text):
    try:
        def unique(pairs):
            result={}
            for k,v in pairs:
                if k in result:raise ValueError('duplicate key')
                result[k]=v
            return result
        value=json.loads(text,object_pairs_hook=unique)
        if not isinstance(value,dict) or set(value)!={'action','semantic_answer'}:return None
        if value['action']!='answer' or value['semantic_answer'] not in ('left','right','unknown'):return None
        return value['semantic_answer']
    except (ValueError,TypeError):return None


def audit(run):
    run=Path(run);result=json.loads((ART/'results/metrics.json').read_text())
    assert sha256(run/'raw.jsonl')==result['raw_sha256']
    raw=read_jsonl(run/'raw.jsonl');cells={(r['condition'],r['question_id']):r for r in raw}
    items=read_jsonl(ART/'selection.jsonl');gold={r['question_id']:r['semantic_answer'] for r in read_jsonl(ART/'labels.jsonl')}
    checked=0; subsets={}
    for scope,conditions in result['scopes'].items():
        def selected(item):
            q=item['question_id'];status=cells['T-old',q]['tool']['status']
            if scope=='all':return True
            bits=scope.split('/')
            if bits[0]=='frame':return item['frame']==bits[1]
            if bits[0]=='gold':return gold[q]==bits[1]
            if bits[0]=='status':return status==bits[1]
            return (item['frame'],gold[q],status)==tuple(bits)
        selected_items=[r for r in items if selected(r)];subsets[scope]=selected_items
        for c,m in conditions.items():
            predictions={r['question_id']:parse(cells[c,r['question_id']]['raw']['text']) for r in selected_items}
            correct={q:v==gold[q] for q,v in predictions.items()};pairs=defaultdict(list)
            for r in selected_items:pairs[r['source_group']].append(r['question_id'])
            full=[v for v in pairs.values() if len(v)==2]
            assert (m['n'],m['correct'],m['pairs'],m['both_correct'])==(len(selected_items),sum(correct.values()),len(full),sum(all(correct[q] for q in v) for v in full))
            assert m['predictions']==dict(Counter(v if v is not None else 'format_failure' for v in predictions.values()))
            assert m['format_failures']==sum(v is None for v in predictions.values())
            checked+=1
    import random
    ci_checked=0
    for comparison,scopes in result['comparisons'].items():
        a,b=comparison.split(' minus ')
        for scope,expected in scopes.items():
            groups=defaultdict(list)
            for item in subsets[scope]:groups[item['source_group']].append(item['question_id'])
            if not groups:
                assert expected is None
                continue
            values=[]
            for qs in groups.values():
                aa=[parse(cells[a,q]['raw']['text'])==gold[q] for q in qs]
                bb=[parse(cells[b,q]['raw']['text'])==gold[q] for q in qs]
                values.append((sum(aa)-sum(bb),len(qs),int(all(aa))-int(all(bb))))
            rng=random.Random(20260920);single=[];paired=[]
            for _ in range(2000):
                sample=[rng.choice(values) for _ in values]
                single.append(sum(x[0] for x in sample)/sum(x[1] for x in sample))
                full=[x for x in sample if x[1]==2]
                if full:paired.append(sum(x[2] for x in full)/len(full))
            def ci(v):
                if not v:return None
                v.sort();return [v[int(.025*(len(v)-1))],v[int(.975*(len(v)-1))]]
            assert expected['accuracy_ci95']==ci(single)
            assert expected['pair_ci95']==ci(paired)
            ci_checked+=1
    transitions=read_jsonl(ART/'results/transitions.jsonl')
    assert len(transitions)==128
    for r in transitions:
        q=r['question_id'];d=parse(cells['D',q]['raw']['text'])
        for c in CONDITIONS:
            pred=parse(cells[c,q]['raw']['text']);correct=pred==gold[q]
            assert r[c]['correct']==correct
            assert r[c]['correction']==(d!=gold[q] and correct)
            assert r[c]['harm']==(d==gold[q] and not correct)
    evidence=dict(status='passed',integer_cells=checked,bootstrap_comparisons=ci_checked,transitions=128,raw_sha256=sha256(run/'raw.jsonl'),independent_parser=True)
    write_json(ART/'results/independent_scores.json',evidence);print(json.dumps(evidence))

if __name__=='__main__':audit(sys.argv[1])
