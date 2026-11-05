#!/usr/bin/env python
"""Independently audit teacher pixels/tokens, scoring and matched supervision.

Usage: PYTHONPATH=src python scripts/audit_single_turn_teacher.py --run FORMAL_RUN --smoke-run SMOKE_RUN.
Reads both completed stages and dataset; writes audit plus compact raw copies.
No model weights, new predictions, label edits, or inference retries.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image
from mirrorframe.io import read_jsonl, write_json, sha256
from mirrorframe.single_turn_teacher import ART, frozen, decision_history
from mirrorframe.relational_tool_probe import history
from mirrorframe.relational_grounding import canvas
from mirrorframe.pipeline_v1 import Policy, FORCED_PREFIX


def parse(text):
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError('duplicate key')
            result[key]=value
        return result
    try:
        x=json.loads(text,object_pairs_hook=unique)
    except (ValueError,TypeError):return None
    if x==dict(action='locate'):return x
    if isinstance(x,dict) and set(x)=={'action','semantic_answer'} and x['action']=='answer' and x['semantic_answer'] in ('left','right','unknown'):return x
    return None


def audit(run, smoke_run):
    import torch
    from transformers import AutoProcessor
    started=time.perf_counter();run=Path(run).resolve();p,f=frozen()
    torch.set_num_threads(4)
    processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144
    policy=Policy(None,processor);checked=0;available=0;totals={};formal={};inputs={};copies={}
    bindings={r['question_id']:r['tool'] for r in read_jsonl(ART/'bindings.jsonl')}
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(ART/'labels.jsonl')}
    for stage in ('smoke','formal'):
        out=Path(smoke_run).resolve() if stage=='smoke' else run;status=json.loads((out/'status.json').read_text());cfg=json.loads((out/'config.json').read_text())
        records=read_jsonl(out/'raw.jsonl');items=read_jsonl(ART/('smoke.jsonl' if stage=='smoke' else 'selection.jsonl'))
        by={(r['question_id'],r['condition']):r for r in records}
        expected={(i['question_id'],c) for i in items for c in ('D','T','O','A')}
        assert len(records)==len(expected) and set(by)==expected
        assert status['status']=='complete' and status['raw_sha256']==sha256(out/'raw.jsonl')
        assert cfg['protocol_sha256']==sha256(ART/'protocol.json') and cfg['loaded_lora_sha256']==p['initial_trainable_sha256']
        correct=Counter();pairs={c:defaultdict(list) for c in ('D','T','O','A')};errors=Counter()
        for item in items:
            q=item['question_id'];tool=bindings[q];ok=tool['status']=='ok';available+=int(ok)
            assert sha256(item['image'])==item['image_sha256']
            for c in ('D','T','O','A'):
                r=by[q,c];raw=r['raw'];view=str(out/'views'/(q+'_'+c+'.png')) if ok and c in ('T','O') else None
                h=decision_history(item) if c in ('D','A') else history(item,'V3',view,tool['status'])
                assert r['history']==h and r['tool_status']==tool['status']
                if view:
                    source=tool['view_path'] if c=='T' else item['image']
                    if c=='T':assert sha256(source)==tool['view_sha256']
                    with Image.open(source) as im,Image.open(view) as actual:
                        assert np.array_equal(np.asarray(canvas(im)),np.asarray(actual))
                prefix='' if c=='A' else FORCED_PREFIX
                assert raw['forced_prefix']==prefix
                key=json.dumps(h,sort_keys=True)+prefix
                if key not in inputs:inputs[key]=policy.batch(h,prefix)['input_ids'][0].tolist()
                assert raw['input_ids']==inputs[key]
                assert raw['generated_text']==processor.tokenizer.decode(raw['completion_ids'],skip_special_tokens=True)
                assert raw['text']==prefix+raw['generated_text']
                assert raw['generated_tokens']==len(raw['completion_ids']) and raw['input_tokens']==len(inputs[key])
                for im in r['images']:assert sha256(im['path'])==im['sha256']
                a=parse(raw['text']);assert a==r['action']
                pred=a.get('semantic_answer') if a else None
                assert pred==r['semantic_answer']
                correct[c]+=int(pred==labels[q]);pairs[c][item['pair_id']].append(pred==labels[q]);errors[c]+=int(a is None)
                assert r['reuse_of']==('T' if c=='O' and not ok else None)
                if r['reuse_of']:assert raw==by[q,'T']['raw']
                checked+=1
            # T/O identical tokens and text; only actual available pixels differ.
            assert by[q,'T']['raw']['input_ids']==by[q,'O']['raw']['input_ids']
        totals[stage]=dict(correct=dict(correct),paired_correct={c:sum(all(v) for v in g.values()) for c,g in pairs.items()},format_errors=dict(errors),records=len(records),
            actual_generations=sum(r['reuse_of'] is None for r in records),
            generation_seconds=sum(r['raw']['generation_seconds'] for r in records if r['reuse_of'] is None))
        if stage=='formal':formal=by
        dest=ART/'completed'/stage;dest.mkdir(parents=True,exist_ok=True)
        for name in ('raw.jsonl','config.json','status.json'):
            target=dest/name
            if target.exists():assert sha256(target)==sha256(out/name)
            else:shutil.copyfile(out/name,target)
            copies[str(target.relative_to(ART))]=sha256(target)
    dataset=ART/'dataset';manifest=json.loads((dataset/'manifest.json').read_text())
    a=read_jsonl(dataset/'Control.jsonl');b=read_jsonl(dataset/'Agent.jsonl')
    assert len(a)==len(b)==manifest['slots_per_arm']
    calls=[];counts=Counter();expected_slots=[]
    for item in read_jsonl(ART/'selection.jsonl'):
        q=item['question_id'];g=labels[q];d,t,o=[formal[q,c]['semantic_answer'] for c in ('D','T','O')]
        valid=all(x in ('left','right') for x in (d,t,o));ok=bindings[q]['status']=='ok'
        call=valid and ok and d!=g and t==g and o!=g
        active=call or d==g
        counts['call']+=int(call);counts['active']+=int(active)
        counts['correction']+=int(valid and ok and d!=g and t==g);counts['harm']+=int(d==g and t!=g)
        if call:calls.append(dict(question_id=q,gold=g,frame=item['frame']))
        for rep in range(4 if call else 1):
            expected_slots.extend([(q,'decision',rep,active,call),(q,'tool_answer',rep,True,call)])
    assert len(expected_slots)==len(a)
    for x,y,expected in zip(a,b,expected_slots):
        q,task,rep,active,call=expected
        assert (x['question_id'],x['task'],x['repeat'],x['active'],x['call'])==expected
        assert {k:v for k,v in x.items() if k!='target'}=={k:v for k,v in y.items() if k!='target'}
        assert x['weight']==int(active)
        assert x['history']==formal[q,'D' if task=='decision' else 'T']['history']
        assert x['target']==dict(action='answer',semantic_answer=labels[q])
        assert y['target']==(dict(action='locate') if call and task=='decision' else x['target'])
    from mirrorframe.trajectory_dialogue import masked_batch
    masks={}
    for row in a+b:
        key=json.dumps([row['history'],row['target']],sort_keys=True)
        if key in masks:continue
        batch,mask=masked_batch(processor,row['history'],row['target'])
        prefix=mask['prefix_tokens'];ids=batch['input_ids'][0];target=batch['labels'][0]
        assert torch.all(target[:prefix]==-100) and torch.equal(target[prefix:],ids[prefix:])
        assert len(ids)<=8192
        masks[key]=dict(prefix_tokens=prefix,supervised_tokens=mask['supervised_tokens'],tokens=len(ids))
    for k,v in counts.items():assert manifest['counts'].get(k,0)==v
    for key in ('correct','paired_correct'):assert totals['formal'][key]==manifest[key]
    result=dict(status='passed',run=str(run),protocol_sha256=sha256(ART/'protocol.json'),
        script_sha256=sha256(__file__),records_verified=checked,unique_histories=len(inputs),
        totals=totals,counts=dict(counts),visual_calls=calls,slots_per_arm=len(a),
        matched_slot_audit=True,assistant_only_masks_verified=len(masks),max_training_tokens=max(x['tokens'] for x in masks.values()),saved_predictions_reparsed=True,actual_processor_ids_verified=True,
        pixels_reconstructed=True,compact_sha256=copies,CPU_seconds=time.perf_counter()-started,evidence_verified=False)
    write_json(ART/'audit.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('compact_sha256','visual_calls')},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);parser.add_argument('--smoke-run',required=True);args=parser.parse_args();audit(args.run,args.smoke_run)
