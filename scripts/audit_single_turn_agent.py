#!/usr/bin/env python
"""Audit matched training, actual inputs/actions and fixed calibration gains.

Usage: PYTHONPATH=src python scripts/audit_single_turn_agent.py --run RUN.
Requires complete controller; independently scores gold after inference and
checks saved tensors, exact processor IDs, tool pixels and live execution files.
Writes compact records/report; never reruns training/inference or edits labels.
"""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image
from mirrorframe.io import read_jsonl, write_json, sha256
from mirrorframe.single_turn_agent import ART, protocol, schedule
from mirrorframe.single_turn_teacher import ART as TEACHER, decision_history
from mirrorframe.relational_tool_probe import history as final_history
from mirrorframe.relational_grounding import canvas
from mirrorframe.pipeline_v1 import Policy, FORCED_PREFIX
from mirrorframe.pipeline_training import saved_hash
from mirrorframe.trajectory_dialogue import masked_batch


def parse(text):
    def unique(pairs):
        obj={}
        for k,v in pairs:
            if k in obj:raise ValueError('duplicate')
            obj[k]=v
        return obj
    try:x=json.loads(text,object_pairs_hook=unique)
    except (ValueError,TypeError):return None
    if x==dict(action='locate'):return x
    if isinstance(x,dict) and set(x)=={'action','semantic_answer'} and x['action']=='answer' and x['semantic_answer'] in ('left','right','unknown'):return x
    return None


def run_audit(run):
    import torch
    from transformers import AutoProcessor
    tick=time.perf_counter();run=Path(run).resolve();p,f=protocol()
    state=json.loads((run/'controller.json').read_text());assert state['status']=='complete'
    assert len(state['stages'])==8 and all(s['exit_code']==0 for s in state['stages'])
    torch.set_num_threads(4);processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144
    policy=Policy(None,processor);encoded={};checks=0;training={};compact={};masks={}
    def archive(stage,names):
        dest=ART/'completed'/stage;dest.mkdir(parents=True,exist_ok=True)
        for name in names:
            source=run/stage/name;target=dest/name;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha256(target)==sha256(source)
            else:shutil.copyfile(source,target)
            compact[str(target.relative_to(ART))]=sha256(target)
    def config(stage):
        c=json.loads((run/stage/'config.json').read_text());assert c['protocol_sha256']==sha256(ART/'protocol.json')
        for n,digest in f['sources'].items():assert c['provenance']['source_sha256'][n]==digest
        return c
    def turn(h,raw,prefix):
        nonlocal checks
        assert raw['forced_prefix']==prefix
        key=json.dumps(h,sort_keys=True)+prefix
        if key not in encoded:encoded[key]=policy.batch(h,prefix)['input_ids'][0].tolist()
        assert encoded[key]==raw['input_ids']
        assert raw['generated_text']==processor.tokenizer.decode(raw['completion_ids'],skip_special_tokens=True)
        assert raw['text']==prefix+raw['generated_text']
        assert len(raw['completion_ids'])==raw['generated_tokens'] and len(raw['input_ids'])==raw['input_tokens']
        checks+=1
    for stage in ('smoke','train_Control','train_Agent'):
        c=config(stage);d=run/stage;s=json.loads((d/'training.json').read_text());init=json.loads((d/'initialization.json').read_text())
        rows=read_jsonl(d/'examples.jsonl');steps=read_jsonl(d/'steps.jsonl')
        assert s['status']=='complete' and s['effective_updates']==s['updates']==(1 if stage=='smoke' else 67)
        assert len(rows)==(8 if stage=='smoke' else 530)
        assert init['initial_trainable_sha256']==s['initial_trainable_sha256']==p['initial_trainable_sha256']
        assert s['examples_sha256']==sha256(d/'examples.jsonl') and s['steps_sha256']==sha256(d/'steps.jsonl')
        if stage!='smoke':
            original=read_jsonl(TEACHER/'dataset'/f"{c['arm']}.jsonl")
            assert rows==[original[i] for i in json.loads((ART/'order.json').read_text())]
        for j,step in enumerate(steps):
            group=rows[j*8:j*8+8];assert step['update']==j+1 and step['offset']==j*8
            assert step['slots']==len(group) and step['active']==sum(r['active'] for r in group)
            assert step['lr']==5e-5*schedule(j+1,67) and step['gradient_norm']>0
            counts=[]
            for row in group:
                key=json.dumps([row['history'],row['target']],sort_keys=True)
                if key not in masks:
                    batch,mask=masked_batch(processor,row['history'],row['target'])
                    prefix=mask['prefix_tokens'];ids=batch['input_ids'][0];lbl=batch['labels'][0]
                    assert torch.all(lbl[:prefix]==-100) and torch.equal(lbl[prefix:],ids[prefix:])
                    masks[key]=(mask['supervised_tokens'],int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2))
                counts.append(masks[key] if row['active'] else (0,0))
            assert step['supervised_tokens']==sum(x[0] for x in counts)
            assert step['visual_tokens']==sum(x[1] for x in counts)
        actual=saved_hash(d/'adapter/adapter_model.safetensors',init['parameter_order'])
        assert actual==s['final_trainable_sha256']!=p['initial_trainable_sha256'] and s['parameter_l1_change']>0
        for name,digest in s['adapter']['sha256'].items():assert sha256(d/'adapter'/name)==digest
        training[stage]=s;archive(stage,['config.json','initialization.json','examples.jsonl','steps.jsonl','training.json','status.json'])
    a=read_jsonl(run/'train_Control/examples.jsonl');b=read_jsonl(run/'train_Agent/examples.jsonl')
    for x,y in zip(a,b):
        assert {k:v for k,v in x.items() if k!='target'}=={k:v for k,v in y.items() if k!='target'}
        assert (x['target']!=y['target'])==(x['task']=='decision' and x['call'])
    config('reload');reload_status=json.loads((run/'reload/status.json').read_text())
    assert reload_status['loaded_lora_sha256']==training['smoke']['final_trainable_sha256']
    reload_rows=read_jsonl(run/'reload/raw.jsonl');assert len(reload_rows)==8
    for row in reload_rows:turn(row['history'],row['raw'],'')
    archive('reload',['config.json','status.json','raw.jsonl'])
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    metrics={};by_stage={};live_success=0;live_calls=0
    for stage in ('eval_V640','eval_Control','eval_Agent','live'):
        c=config(stage);is_live=stage=='live';d=run/stage;status=json.loads((d/'status.json').read_text())
        assert status['status']=='complete' and status['raw_sha256']==sha256(d/'raw.jsonl')
        expected=p['initial_trainable_sha256'] if stage=='eval_V640' else training['train_Agent' if is_live else stage.replace('eval_','train_')]['final_trainable_sha256']
        assert c['loaded_lora_sha256']==expected
        items=read_jsonl(ART/('live.jsonl' if is_live else 'calibration.jsonl'));items={i['question_id']:i for i in items}
        rows=read_jsonl(d/'raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows};modes=('FIXED','DYNAMIC') if is_live else ('DIRECT','FIXED','DYNAMIC')
        assert len(rows)==len(by)==len(items)*len(modes) and set(by)=={(q,m) for q in items for m in modes}
        results={}
        for mode in modes:
            correct=0;pairs=defaultdict(list);calls=errors=unknown=0;frame=Counter();side=Counter();cost=Counter()
            for q,item in items.items():
                r=by[q,mode];ts=r['turns'];tool=r['tool'];calls+=r['tool_requests']
                assert sha256(item['image'])==item['image_sha256']
                if mode!='FIXED':
                    assert ts[0]['history']==decision_history(item);turn(ts[0]['history'],ts[0]['raw'],'' if mode=='DYNAMIC' else FORCED_PREFIX)
                    action=parse(ts[0]['raw']['text']);assert action==r['action']
                else:action=None
                expect_tool=mode=='FIXED' or action==dict(action='locate')
                assert bool(tool)==expect_tool and r['tool_requests']==int(expect_tool)
                assert len(ts)==(2 if expect_tool and mode=='DYNAMIC' else 1)
                if expect_tool:
                    view=None
                    if tool['status']=='ok':
                        assert sha256(tool['view_path'])==tool['view_sha256']
                        view=str(d/'views'/(q+'_'+mode+'.png'))
                        with Image.open(tool['view_path']) as source,Image.open(view) as actual:
                            assert np.array_equal(np.asarray(canvas(source)),np.asarray(actual))
                    expected_h=final_history(item,'V3',view,tool['status']);assert ts[-1]['history']==expected_h
                    turn(ts[-1]['history'],ts[-1]['raw'],FORCED_PREFIX)
                    if is_live:
                        assert tool['execution_mode']=='actual_on_demand' and tool['cache_hits']==0
                        assert sha256(tool['actual_record'])==tool['actual_sha256']
                        backend=json.loads(Path(tool['actual_record']).read_text())
                        assert backend['image_sha256']==item['image_sha256'] and backend['question']==item['question']
                        if mode=='DYNAMIC':live_calls+=1;live_success+=int(tool['status']=='ok' and tool['current_backend_calls']>0)
                    else:assert tool['execution_mode']=='cache_replay'
                final=parse(ts[-1]['raw']['text']);pred=final.get('semantic_answer') if final else None
                assert pred==r['semantic_answer'];hit=pred==labels[q];correct+=hit;pairs[item['pair_id']].append(hit)
                errors+=int(final is None);unknown+=int(pred=='unknown');frame[item['frame']]+=hit;side[labels[q]]+=hit
                assert sum(t['raw']['generated_tokens'] for t in ts)<=256
                for t in ts:
                    for k in ('input_tokens','generated_tokens','visual_tokens','generation_seconds','image_encodings'):cost[k]+=t['raw'][k]
            results[mode]=dict(correct=correct,questions=len(items),pairs=sum(all(v) for v in pairs.values() if len(v)==2),complete_pairs=sum(len(v)==2 for v in pairs.values()),calls=calls,format_errors=errors,unknown=unknown,frame_correct=dict(frame),side_correct=dict(side),cost=dict(cost))
        metrics[stage]=results;by_stage[stage]=by;archive(stage,['config.json','status.json','raw.jsonl'])
        if is_live:archive(stage,[str(path.relative_to(d)) for path in sorted(d.glob('actual_tool_*/raw.json'))])
    ag=metrics['eval_Agent'];co=metrics['eval_Control'];g=ag['DYNAMIC']
    gate=g['pairs']>ag['DIRECT']['pairs'] and g['pairs']>co['DYNAMIC']['pairs'] and g['correct']>=max(ag['DIRECT']['correct'],co['DYNAMIC']['correct']) and live_success>0
    # Fixed source bootstrap reports paired differences; never selects checkpoints.
    items=read_jsonl(ART/'calibration.jsonl');groups=defaultdict(list)
    for i in items:groups[i['pair_id']].append(i['question_id'])
    intervals={};rng=np.random.default_rng(20261106);indices=rng.integers(0,len(groups),size=(2000,len(groups)))
    for stage,mode in [('eval_Agent','DIRECT'),('eval_Control','DYNAMIC')]:
        delta=[]
        for qs in groups.values():
            lhs=all(by_stage['eval_Agent'][q,'DYNAMIC']['semantic_answer']==labels[q] for q in qs)
            rhs=all(by_stage[stage][q,mode]['semantic_answer']==labels[q] for q in qs)
            delta.append(int(lhs)-int(rhs))
        values=np.asarray(delta);intervals[stage+'_'+mode]=dict(pair_difference_pp=float(values.mean()*100),ci95_pp=np.quantile(values[indices].mean(axis=1)*100,[.025,.975]).tolist())
    result=dict(status='passed',run=str(run),training=training,metrics=metrics,pair_differences=intervals,
        live_autonomous_calls=live_calls,live_successful_autonomous_calls=live_success,development_gain_gate=gate,
        rl_ready=False,rl_checks_not_run=True,records_turns_verified=checks,unique_inputs=len(encoded),matched_training=True,training_masks_verified=len(masks),
        compact_sha256=compact,protocol_sha256=sha256(ART/'protocol.json'),audit_script_sha256=sha256(__file__),CPU_seconds=time.perf_counter()-tick,evidence_verified=False)
    write_json(ART/'audit.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('training','compact_sha256')},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);run_audit(parser.parse_args().run)
