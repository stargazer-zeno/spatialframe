#!/usr/bin/env python
"""Independently audit real box-only probe inputs, pixels, answers and scores.

Usage: PYTHONPATH=src python scripts/audit_box_observation_probe.py --run RUN.
Reads immutable automatic executions and raw generation records; reconstructs
geometry eligibility/rendering/tokens, recomputes source metrics, archives compact
evidence. No VLM inference, gold correction, new annotation or held evaluation.
"""
import argparse
from collections import defaultdict,Counter
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from mirrorframe.box_observation_probe import ART,protocol
from mirrorframe.pipeline_v1 import Policy,FORCED_PREFIX
from mirrorframe.relational_tool_probe import PROMPT
from mirrorframe.io import read_jsonl,write_json,sha256
from audit_decoupled_router import parse


def audit(run):
    import torch
    from transformers import AutoProcessor
    tick=time.perf_counter();torch.set_num_threads(4);p,f,c=protocol();run=Path(run).resolve()
    controller=json.loads((run/'controller.json').read_text())
    assert controller['status']=='complete' and [s['stage'] for s in controller['stages']]==['smoke','collect','report'] and all(s['exit_code']==0 for s in controller['stages'])
    proc=AutoProcessor.from_pretrained(p['model'],local_files_only=True);proc.image_processor.max_pixels=262144;proc.image_processor.size['longest_edge']=262144
    policy=Policy(None,proc);encoded={};bindings={r['question_id']:r for r in read_jsonl(ART/'bindings.jsonl')};labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    expected_results=json.loads((ART/'results.json').read_text());results={};compact={};changed=Counter();total=0;timing=defaultdict(float);transitions={}
    for stage,cohort in [('smoke','smoke'),('collect','fit')]:
        out=run/stage;cfg=json.loads((out/'config.json').read_text());status=json.loads((out/'status.json').read_text())
        assert cfg['protocol_sha256']==sha256(ART/'protocol.json') and cfg['loaded_lora_sha256']==status['final_lora_sha256']==f['answer_lora_sha256']
        for n,h in c['sources'].items():assert cfg['provenance']['source_sha256'][n]==h
        for n,h in f['sources'].items():assert cfg['provenance']['source_sha256'][n]==h
        assert status['status']=='complete' and status['raw_sha256']==sha256(out/'raw.jsonl')
        items=read_jsonl(ART/(cohort+'.jsonl'));rows=read_jsonl(out/'raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows}
        assert len(rows)==len(by)==len(items)*2==status['new_generations']
        assert set(by)=={(r['question_id'],m) for r in items for m in ('B','O')}
        source=c['teachers'][cohort];old=Path(source['run']);assert sha256(old/'raw.jsonl')==source['raw_sha256'] and sha256(old/'config.json')==source['config_sha256']
        teacher={(r['question_id'],r['mode']):r for r in read_jsonl(old/'raw.jsonl')};pred={m:[] for m in ('D','T','B','O')};available=[]
        for item in items:
            q=item['question_id'];binding=bindings[q];e=binding['execution'];assert sha256(e['path'])==e['sha256'] and sha256(item['image'])==item['image_sha256']
            execution=json.loads(Path(e['path']).read_text());assert execution['image_sha256']==item['image_sha256'];tool=execution['tool']
            with Image.open(item['image']) as source_image:
                w,h=source_image.size;boxes=[tool.get(k,{}) for k in ('selected_owner','selected_target')]
                valid=tool.get('is_gold') is False and (tool.get('status')=='ok' or tool.get('error')=='ValueError: missing or low-confidence anchor') and tool.get('query_trace',{}).get('status')=='ok'
                for obj in boxes:
                    b=obj.get('box');score=obj.get('score')
                    valid=valid and isinstance(b,list) and len(b)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in b)
                    valid=valid and type(score) in (int,float) and math.isfinite(score) and score>=.25
                    if valid:valid=0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h
                if valid:
                    s,t=[obj['box'] for obj in boxes];cx=(t[0]+t[2])/2;cy=(t[1]+t[3])/2
                    valid=s[0]-.1*(s[2]-s[0])<=cx<=s[2]+.1*(s[2]-s[0]) and s[1]-.1*(s[3]-s[1])<=cy<=s[3]+.1*(s[3]-s[1])
                obs=binding['observation'];assert (obs['status']=='ok')==bool(valid);available.append(bool(valid));changed[cohort+':'+tool['status']+'->'+obs['status']]+=1
                if valid:assert obs['boxes']==dict(subject_box=boxes[0]['box'],target_box=boxes[1]['box'])
                else:assert obs['boxes'] is None
                for mode in ('B','O'):
                    r=by[q,mode];assert r['observation']==obs and r['execution_sha256']==e['sha256'];content=[dict(type='image',image=item['image'])]
                    if valid:
                        path=out/'views'/(q+'_'+mode+'.png');im=source_image.convert('RGB').copy()
                        if mode=='B':
                            draw=ImageDraw.Draw(im);draw.rectangle(boxes[0]['box'],outline='#2780e3',width=2);draw.rectangle(boxes[1]['box'],outline='#ffab00',width=3)
                        wanted=ImageOps.pad(im,(512,512),method=Image.Resampling.LANCZOS,color=(32,32,32))
                        with Image.open(path) as actual:assert np.array_equal(np.asarray(wanted),np.asarray(actual))
                        assert r['view_sha256']==sha256(path);content.append(dict(type='image',image=str(path)))
                    else:assert r['view_sha256'] is None
                    content.append(dict(type='text',text=PROMPT+item['question']+'\n附加视图状态：'+obs['status']));expected=[dict(role='user',content=content)];assert expected==r['history']
                    key=json.dumps(expected,sort_keys=True)
                    if key not in encoded:encoded[key]=policy.batch(expected,FORCED_PREFIX)['input_ids'][0].tolist()
                    raw=r['raw'];assert raw['input_ids']==encoded[key] and raw['generated_text']==proc.tokenizer.decode(raw['completion_ids'],skip_special_tokens=True) and raw['text']==FORCED_PREFIX+raw['generated_text']
                    answer=parse(raw['text']);assert answer==r['semantic_answer'];pred[mode].append(answer);total+=1;timing[cohort]+=raw['generation_seconds']
            for mode in ('D','T'):
                oldrow=teacher[q,mode];answer=parse(oldrow['raw']['text']);assert answer==oldrow['semantic_answer'];pred[mode].append(answer)
        hits={m:[v==labels[r['question_id']] for v,r in zip(vs,items)] for m,vs in pred.items()};metrics={}
        for mode,values in hits.items():
            groups=defaultdict(list)
            for r,v in zip(items,values):groups[r['source_group']].append(v)
            assert all(len(v)==2 for v in groups.values())
            metrics[mode]=dict(correct=sum(values),pairs=sum(all(v) for v in groups.values()),format_errors=sum(a not in ('left','right','unknown') for a in pred[mode]))
        strict=[r['question_id'] for i,r in enumerate(items) if available[i] and hits['B'][i] and not hits['D'][i] and not hits['O'][i]];sides=sorted({labels[q] for q in strict})
        gate=metrics['B']['correct']>max(metrics[m]['correct'] for m in ('D','O')) and metrics['B']['pairs']>=max(metrics[m]['pairs'] for m in ('D','O')) and len(strict)>=4 and sides==['left','right']
        result=dict(questions=len(items),metrics=metrics,available=sum(available),strict_opportunities=strict,strict_sides=sides,opportunity_gate=gate,raw_sha256=status['raw_sha256']);assert result==expected_results['results'][cohort];results[cohort]=result
        transitions[cohort]={m:dict(corrections=sum(b and not a for a,b in zip(hits[m],hits['B'])),harms=sum(a and not b for a,b in zip(hits[m],hits['B']))) for m in ('D','T','O')}
        for name in ('raw.jsonl','config.json','status.json'):
            dest=ART/'completed'/stage/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert sha256(dest)==sha256(out/name)
            else:shutil.copyfile(out/name,dest)
            compact[str(dest.relative_to(ART))]=sha256(dest)
    assert total==272 and expected_results['selected']==('BOX_ONLY' if results['fit']['opportunity_gate'] else None)
    result=dict(status='passed',run=str(run),script_sha256=sha256(__file__),protocol_sha256=sha256(ART/'protocol.json'),new_generations=total,unique_histories=len(encoded),generation_seconds=dict(timing),availability_transitions=dict(changed),results=results,transitions=transitions,autonomous_gain_proven=False,rl_entry=False,evidence_verified=False,seconds=time.perf_counter()-tick)
    write_json(ART/'audit.json',result);write_json(ART/'compact_manifest.json',dict(source_run=str(run),files=compact));write_json(ART/'resource_index.json',dict(source_run=str(run),controller=controller,teachers=c['teachers'],answer_adapter=f['answer_adapter'],answer_lora_sha256=f['answer_lora_sha256'],git_tracked='protocol, inputs, execution bindings, compact raw, results and audit',transfer_required='NAS original automatic executions, teacher runs, base model/adapter, images and environment',regenerable='box and unmarked views from bound original pixels and predictions',held_sources_unrun=36))
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);audit(parser.parse_args().run)
