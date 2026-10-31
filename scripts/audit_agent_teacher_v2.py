#!/usr/bin/env python
"""Independent raw recount and saved-tensor audit for Agent-v2 delivery.

Usage: python scripts/audit_agent_teacher_v2.py --run MATCHED_RUN.
Reads raw and report without importing its scoring routines; independently
parses JSON, bootstraps source groups and compares original/final LoRA tensors.
Writes bound audit evidence, never repairs predictions or restarts compute.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mirrorframe.io import read_jsonl, write_json, sha256

ART=ROOT/'artifacts/agent_teacher_v2'


def side(text):
    def pairs(items):
        if len(items)!=len(dict(items)):raise ValueError('duplicate key')
        return dict(items)
    try:
        obj=json.loads(text,object_pairs_hook=pairs)
        if isinstance(obj,dict) and set(obj)=={'action','semantic_answer'} and obj['action']=='answer' and obj['semantic_answer'] in ('left','right','unknown'):
            return obj['semantic_answer']
    except (ValueError,TypeError):pass
    return None


def ci(groups):
    rng=random.Random(20260920);values=list(groups.values());means=[]
    for _ in range(2000):
        total=n=0
        for _ in values:
            draw=values[rng.randrange(len(values))];total+=sum(draw);n+=len(draw)
        means.append(total/n)
    means.sort();return [means[50],means[1950]]


def audit(run):
    p=json.loads((ART/'protocol.json').read_text());out=ART/'results';run=Path(run)
    freeze=json.loads((run/'training_source_freeze.json').read_text())
    if freeze['protocol_sha256']!=sha256(ART/'protocol.json'):raise ValueError('training freeze protocol changed')
    stages=[path for path in run.iterdir() if path.is_dir() and path.name.startswith(('smoke_','train_','eval_','online_'))]
    if len(stages)!=14:raise ValueError('missing completed compute stage')
    for path in stages:
        config=json.loads((path/'config.json').read_text())
        for file,digest in freeze['sources'].items():
            name=Path(file).name
            if config['provenance']['source_sha256'][name]!=digest or sha256(path/'source_snapshot'/name)!=digest:
                raise ValueError('runtime source differs from training freeze')
    metrics=json.loads((out/'metrics.json').read_text())
    sources=json.loads((out/'source_manifest.json').read_text());cells={}
    for key,source in sources.items():
        raw=Path(source['path'])/'raw.jsonl'
        if sha256(raw)!=source['raw_sha256']:raise ValueError('raw changed')
        arm='Old-Agent-reference' if key=='historical_Agent_reference' else next(a for a in ['V640','A-Control','Agent-v2'] if key.endswith('_'+a))
        for row in read_jsonl(raw):
            if arm=='Old-Agent-reference' and row['mode']!='DYNAMIC':continue
            k=arm+'/'+row['mode'];qid=row['question_id']
            if qid in cells.setdefault(k,{}):raise ValueError('duplicate raw')
            if side(row['turns'][-1]['raw']['text'])!=row['semantic_answer']:raise ValueError('raw/parsed mismatch')
            cells[k][qid]=row
    labels={r['question_id']:r for r in read_jsonl(p['labels'])}
    items=[r for r in read_jsonl(ROOT/'artifacts/visual_agent_rl_v1/inputs.jsonl') if r['split'] in ('calibration','old_dev','new_eval')]
    if any(set(index)!={r['question_id'] for r in items} for index in cells.values()):raise ValueError('full denominator')
    counts={};ncomp=0
    for split,expected in metrics['cells'].items():
        selected=[r for r in items if r['split']==split] if not split.startswith('old_dev_') else [r for r in items if r['split']=='old_dev' and ('reserve_pairs.jsonl' in labels[r['question_id']]['label_origin'])==(split=='old_dev_added20')]
        values={};grouped={};pairbits={}
        for key,index in cells.items():
            predictions={r['question_id']:side(index[r['question_id']]['turns'][-1]['raw']['text']) for r in selected}
            bits={q:int(v==labels[q]['semantic_answer']) for q,v in predictions.items()};values[key]=bits
            grouped[key]=defaultdict(list)
            for r in selected:grouped[key][r['source_group']].append(bits[r['question_id']])
            if any(len(v)!=2 for v in grouped[key].values()):raise ValueError('two questions per source required')
            pairbits[key]={k:int(all(v)) for k,v in grouped[key].items()}
            ex=expected[key];record=(sum(bits.values()),sum(pairbits[key].values()),len(selected),len(pairbits[key]))
            if record!=(ex['correct'],ex['pair_correct'],ex['n'],ex['pair_n']):raise ValueError('integer mismatch '+key)
            if ex['accuracy_ci95']!=ci(grouped[key]) or ex['pair_ci95']!=ci({k:[v] for k,v in pairbits[key].items()}):raise ValueError('cell bootstrap')
            statuses=Counter('format_failure' if v is None else 'unknown' if v=='unknown' else 'answered' for v in predictions.values())
            if dict(statuses)!=ex['status_counts']:raise ValueError('format/unknown counts')
            for frame in ('body','screen'):
                subset=[r['question_id'] for r in selected if r['frame']==frame]
                if ex['frames'][frame]!={'n':len(subset),'correct':sum(bits[q] for q in subset)}:raise ValueError('frame counts')
            for value in ('left','right'):
                subset=[r['question_id'] for r in selected if r['frame']=='body' and labels[r['question_id']]['semantic_answer']==value]
                if (ex['body_recall'][value]['n'],ex['body_recall'][value]['correct'])!=(len(subset),sum(bits[q] for q in subset)):raise ValueError('body recalls')
            records=[index[r['question_id']] for r in selected];tools=[r['tool'] for r in records if r['tool']]
            if (ex['tools']['requests'],ex['tools']['success'],ex['tools']['unavailable'])!=(len(tools),sum(t['status']=='ok' for t in tools),sum(t['status']=='unavailable' for t in tools)):raise ValueError('tool counts')
            counts[split+'/'+key]=dict(correct=record[0],pair_correct=record[1],n=record[2],pair_n=record[3])
        for name,ex in metrics['comparisons'][split].items():
            a,b=name.split('__');groups=defaultdict(list)
            for r in selected:groups[r['source_group']].append(values[b][r['question_id']]-values[a][r['question_id']])
            deltas=[v for vs in groups.values() for v in vs]
            pd={k:[pairbits[b][k]-v] for k,v in pairbits[a].items()};pv=[v[0] for v in pd.values()]
            for scores,expected_cell,clusters in ((deltas,ex,groups),(pv,ex['pairs'],pd)):
                if (scores.count(1),scores.count(-1),sum(scores)/len(scores))!=(expected_cell['wrong_to_right'],expected_cell['right_to_wrong'],expected_cell['net_accuracy_change']):raise ValueError('paired transitions')
                if ci(clusters)!=expected_cell['net_change_ci95']:raise ValueError('paired bootstrap')
            ncomp+=1
    # Actual initial and final serialized tensors, independent of trainer summaries.
    from safetensors.torch import load_file
    initial=load_file(str(Path(p['initial_adapter']['path'])/'adapter_model.safetensors'))
    weights={}
    for arm in p['arms']:
        path=run/('train_'+arm);final=load_file(str(path/'adapter/adapter_model.safetensors'))
        if set(initial)!=set(final):raise ValueError('adapter structure mismatch')
        init=json.loads((path/'initialization.json').read_text())
        initial_names={k.replace('.lora_A.weight','.lora_A.default.weight').replace('.lora_B.weight','.lora_B.default.weight'):v for k,v in initial.items()}
        h=hashlib.sha256()
        for name in init['trainable_parameter_order']:
            h.update(name.encode());h.update(initial_names.pop(name).float().numpy().tobytes())
        if initial_names or h.hexdigest()!=init['initial_trainable_sha256'] or h.hexdigest()!=p['initial_trainable_sha256']:
            raise ValueError('serialized common V640 initialization mismatch')
        changed=sum(not __import__('torch').equal(initial[k],final[k]) for k in initial)
        delta=sum(float((initial[k].float()-final[k].float()).abs().sum()) for k in initial)
        info=json.loads((path/'training.json').read_text());steps=read_jsonl(path/'steps.jsonl')
        if changed==0 or delta<=0 or info['initial_trainable_sha256']!=p['initial_trainable_sha256']:raise ValueError('no genuine common-start update')
        if abs(delta-info['parameter_l1_change'])>max(1e-6,1e-6*delta):raise ValueError('serialized weight delta mismatch')
        if len(steps)!=2560 or sum(s['optimizer_updated'] for s in steps)!=320:raise ValueError('training step denominator')
        if any(s['loss']!=0 or s['supervised_token_ids'] for s in steps if not s['active']):raise ValueError('masked slot loss')
        weights[arm]=dict(changed_tensors=changed,total_tensors=len(initial),parameter_l1_change=delta,
            adapter_sha256=sha256(path/'adapter/adapter_model.safetensors'),initial_adapter_sha256=sha256(Path(p['initial_adapter']['path'])/'adapter_model.safetensors'))
    evidence=dict(status='passed',cells=len(counts),comparisons=ncomp,counts=counts,weights=weights,
        metrics_sha256=sha256(out/'metrics.json'),source_manifest_sha256=sha256(out/'source_manifest.json'),evidence_verified=False)
    write_json(out/'independent_recount.json',evidence)
    return evidence


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    print(json.dumps(audit(parser.parse_args().run),ensure_ascii=False))
