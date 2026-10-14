"""Describe class bias, formatting sensitivity and costs of completed SFT results.

Usage: python scripts/analyze_assisted_sft.py. Reads verified compact predictions,
accepted dev labels and historical fixed-tool costs; writes analysis.json without
changing primary scores, labels, checkpoints or experiment conditions.
"""
from collections import Counter
import json
from pathlib import Path

from mirrorframe.assisted_sft import ROOT, DATA
from mirrorframe.io import read_jsonl, write_json, sha256
from mirrorframe.paired_diagnostic import parse
from mirrorframe.overlay_report import sensitivity_answer
from mirrorframe.fixed_tool_report import summary


def class_metrics(gold, predictions):
    """Keep missing/invalid answers in denominators and average both side recalls."""
    if len(gold)!=len(predictions):raise ValueError('gold/prediction coverage mismatch')
    counts=Counter(gold);matrix=Counter(zip(gold,predictions))
    recall={side:matrix[(side,side)]/counts[side] if counts[side] else None for side in ('left','right')}
    return dict(gold=dict(counts),predicted=dict(Counter(str(x) for x in predictions)),
        confusion={side:{str(pred):n for (truth,pred),n in matrix.items() if truth==side} for side in ('left','right')},
        recall=recall,balanced_accuracy=sum(recall.values())/2 if all(v is not None for v in recall.values()) else None)


def main():
    verification=json.loads((ROOT/'results_verification.json').read_text())
    data=read_jsonl(DATA);gold={r['sample_id']:r for r in data if r['split']=='dev'}
    details={};records={}
    for name,item in verification['groups'].items():
        file=ROOT/'results'/(name+'.jsonl')
        if sha256(file)!=item['sha256']:raise ValueError('verified predictions changed')
        rows=read_jsonl(file);records[name]={r['sample_id']:r for r in rows};details[name]={}
        for frame in ('body','screen'):
            sub=[r for r in rows if gold[r['sample_id']]['frame']==frame]
            labels=[gold[r['sample_id']]['semantic_answer'] for r in sub]
            predictions=[parse(r['raw']['text'])[0] for r in sub]
            details[name][frame]=dict(**class_metrics(labels,predictions),
                fence_stripped_correct=sum(sensitivity_answer(r['raw']['text'])==truth for r,truth in zip(sub,labels)))
    tools={}
    for folder in ['artifacts/fixed_tool_v1/results','artifacts/expansion_eval_v1/results']:
        for row in read_jsonl(Path(folder)/'tools.jsonl'):
            if row['sample_id'] in gold:
                if row['sample_id'] in tools:raise ValueError('duplicate dev tool record')
                tools[row['sample_id']]=row
    if set(tools)!=set(gold):raise ValueError('tool coverage mismatch')
    costs={name:summary([tools[sid]['elapsed_seconds']+row['raw']['elapsed_seconds'] for sid,row in pred.items()])
           for name,pred in records.items() if name.endswith('_CT')}
    failures=[sid for sid,t in tools.items() if t['status']!='ok']
    fallback_changes=[sid for sid in failures if records['sft_CT'][sid]['raw']['text']!=records['sft_C0'][sid]['raw']['text']]
    write_json(ROOT/'analysis.json',dict(groups=details,
        split_side_counts={split:{frame:dict(Counter(r['semantic_answer'] for r in data if r['split']==split and r['frame']==frame)) for frame in ('body','screen')} for split in ('train','dev')},
        tool_status_counts=dict(Counter(t['status'] for t in tools.values())),tool_calls=sum(t['tool_calls'] for t in tools.values()),
        historical_tool_seconds=sum(t['elapsed_seconds'] for t in tools.values()),tool_plus_answer_costs=costs,
        fallback_questions=len(failures),fallback_raw_changes=fallback_changes,
        cost_scope='Historical CPU tool cost plus measured answer time; current evaluation reuses tools. Excludes loading, rendering and queue; not an online latency benchmark.',
        ci_scope='2000 source-group bootstrap with fixed seed, using v3 manifest gold order. Prior combined reports used parent-plus-new order; Monte Carlo endpoints can differ slightly although raw and integer counts are unchanged.',
        evidence_verified=False,source_sha256=sha256(__file__)))
    print(json.dumps(details,ensure_ascii=False))


if __name__=='__main__':main()
