#!/usr/bin/env python
"""Audit actual owner-type repair, unchanged reuse, pixels/tokens and full scores.

Usage: PYTHONPATH=src python scripts/audit_owner_repair_probe.py --run RUN.
Independently implements owner NMS/type filtering and V3 rendering; binds real
CPU detector/pose records, verifies sentinel invariance and all new generations,
then reconstructs full source-group results. No inference or label mutation.
"""
import argparse
from collections import defaultdict,Counter
import json
import math
from pathlib import Path
import re
import shutil
import time
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from mirrorframe.owner_repair_probe import ART,protocol
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.pipeline_v1 import Policy,FORCED_PREFIX
from mirrorframe.relational_tool_probe import PROMPT
from mirrorframe.query_repair_v3 import adapt
from audit_decoupled_router import parse

WORDS={'person','people','man','woman','boy','girl','baby','child','athlete','player','batter','pitcher','climber','skater'}


def select(candidates,w,h,direction):
    ranked=sorted((c for c in candidates if len(c['box'])==4 and all(math.isfinite(float(v)) for v in c['box']) and 0<=c['box'][0]<c['box'][2]<=w and 0<=c['box'][1]<c['box'][3]<=h and c['score']>=.25),key=lambda c:-c['score']);kept=[]
    def overlap(a,b):
        intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return intersection/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)
    for c in ranked:
        if all(overlap(c['box'],k['box'])<.7 for k in kept):kept.append(c)
    if not kept:return None
    if direction:return sorted(kept,key=lambda c:(c['box'][0]+c['box'][2])/2,reverse=direction=='right')[0]
    if len(kept)>1 and kept[0]['score']-kept[1]['score']<.02:return None
    return kept[0]


def audit(run):
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(4);tick=time.perf_counter();p,f,c=protocol();run=Path(run).resolve();controller=json.loads((run/'controller.json').read_text())
    assert controller['status']=='complete' and [s['stage'] for s in controller['stages']]==['locate','answer','report'] and all(s['exit_code']==0 for s in controller['stages'])
    assert set(c['person_words'])==WORDS;items={r['question_id']:r for cohort in ('fit','smoke') for r in read_jsonl(ART/(cohort+'.jsonl'))};bindings=read_jsonl(ART/'bindings.jsonl');bybind={r['question_id']:r for r in bindings};assert set(items)==set(bybind) and len(bindings)==520
    compact={};statuses={}
    for stage in ('locate','answer'):
        out=run/stage;status=json.loads((out/'status.json').read_text());cfg=json.loads((out/'config.json').read_text());statuses[stage]=status
        assert status['status']=='complete' and status['raw_sha256']==sha256(out/'raw.jsonl') and cfg['protocol_sha256']==sha256(ART/'protocol.json')
        for n,d in {**f['sources'],**c['sources']}.items():assert cfg['provenance']['source_sha256'][n]==d
        for name in ('raw.jsonl','config.json','status.json'):
            dest=ART/'completed'/stage/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert sha256(dest)==sha256(out/name)
            else:shutil.copyfile(out/name,dest)
            compact[str(dest.relative_to(ART))]=sha256(dest)
    assert json.loads((run/'answer/config.json').read_text())['loaded_lora_sha256']==statuses['answer']['final_lora_sha256']==f['answer_lora_sha256']
    oldexec={};unaffected=defaultdict(list);seen=defaultdict(set)
    for b in bindings:
        item=items[b['question_id']];e=b['execution'];path=e['path']
        if path not in oldexec:
            assert sha256(path)==e['sha256'];oldexec[path]=json.loads(Path(path).read_text())
        old=oldexec[path];assert old['image_sha256']==sha256(item['image'])==item['image_sha256'] and adapt(item['question'])==adapt(old['executed_question'])
        t=old['tool'];call=next((r for r in t['calls'] if r['tool']=='locate_owner'),None);choice=t.get('selected_owner')
        if call and 'candidates' in call:
            filtered=[r for r in call['candidates'] if set(re.findall('[a-z]+',str(r.get('label','')).lower()))&WORDS]
            with Image.open(item['image']) as im:w,h=im.size
            assert select(call['candidates'],w,h,t['queries']['direction'])==choice;choice=select(filtered,w,h,t['queries']['direction'])
        assert choice==b['expected_owner'] and b['changed']==(choice!=t.get('selected_owner'))
        cohort=b['cohort']
        if path not in seen[cohort]:
            seen[cohort].add(path)
            if not b['changed'] and t['status']=='ok':unaffected[cohort].append(path)
    sentinels={path for v in unaffected.values() for path in v[:2]}
    for b in bindings:assert b['rerun']==(b['changed'] or b['execution']['path'] in sentinels)
    jobs=read_jsonl(ART/'jobs.jsonl');expected=[];seen=set()
    for b in bindings:
        if b['rerun'] and b['execution']['path'] not in seen:expected.append(b);seen.add(b['execution']['path'])
    assert jobs==expected
    records=read_jsonl(run/'locate/raw.jsonl');assert len(records)==len(jobs)==c['budget']['actual_tool_sources']==statuses['locate']['completed'];observations={};sentinel_count=0;calls=0;backend_seconds=0.;availability=Counter()
    for job,r in zip(jobs,records):
        assert r['job']==job;old=oldexec[job['execution']['path']]['tool'];t=r['tool'];item=items[job['question_id']]
        assert r['image']==item['image'] and r['question']==item['question'] and t['is_gold'] is False and t['version']=='visual_assistance_v1'
        trace=t['owner_filter']['trace'];assert len(trace)==1 and set(t['owner_filter']['person_words'])==WORDS
        original=next(v['candidates'] for v in old['calls'] if v['tool']=='locate_owner');fresh=trace[0]['all_candidates'];assert len(fresh)==len(original)
        for a,b in zip(original,fresh):assert a['label']==b['label'] and np.max(np.abs(np.asarray(a['box']+[a['score']])-np.asarray(b['box']+[b['score']])))<=1e-5
        filtered=[v for v in fresh if set(re.findall('[a-z]+',str(v['label']).lower()))&WORDS];assert filtered==trace[0]['person_candidates']==t['calls'][0]['candidates'];assert t.get('selected_owner')==job['expected_owner']
        assert t['tool_calls']==len(t['calls']);calls+=t['tool_calls'];backend_seconds+=t['elapsed_seconds'];availability[old['status']+'->'+t['status']]+=1
        if job['execution']['path'] in sentinels:
            for key in ('status','observations','selected_owner','selected_target','dense_points','edges','raw_pose'):assert t.get(key)==old.get(key)
            sentinel_count+=1
        with Image.open(item['image']) as source:
            im=source.convert('RGB');w,h=im.size
            if 'raw_pose' in t:
                points=t['raw_pose']['points'][0];scores=t['raw_pose']['scores'][0];expected_dense=[]
                for j in range(5,17):
                    pos=points[j];score=scores[j];valid=all(math.isfinite(v) for v in pos+[score]) and score>=.5 and 0<=pos[0]<=w and 0<=pos[1]<=h
                    expected_dense.append(dict(index=j,position=pos if valid else None,score=score if math.isfinite(score) else None,available=valid))
                assert expected_dense==t['dense_points']
            if t['status']=='ok':
                g=t['observations'];draw=ImageDraw.Draw(im);draw.rectangle(g['subject_box'],outline='#2780e3',width=2);draw.rectangle(g['target_box'],outline='#ffab00',width=3)
                positions=list(g['anonymous_anchors'])
                for point in t['dense_points']:
                    if point['available'] and point['position'] not in positions:positions.append(point['position'])
                for x,y in positions:draw.ellipse((x-3,y-3,x+3,y+3),fill='#00c898')
            assert r['view']['fallback']==(t['status']!='ok') and sha256(r['view']['image'])==r['view']['image_sha256']
            with Image.open(r['view']['image']) as actual:assert np.array_equal(np.asarray(im),np.asarray(actual))
        observations[job['execution']['path']]=r
    proc=AutoProcessor.from_pretrained(p['model'],local_files_only=True);proc.image_processor.max_pixels=262144;proc.image_processor.size['longest_edge']=262144;policy=Policy(None,proc);encoded={}
    rows=read_jsonl(run/'answer/raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows};assert len(by)==len(rows)==c['budget']['new_answers']==statuses['answer']['completed']
    assert set(by)=={(b['question_id'],m) for b in bindings if b['rerun'] for m in ('N','O')}
    for r in rows:
        item=items[r['question_id']];b=bybind[r['question_id']];obs=observations[b['execution']['path']];state='ok' if obs['tool']['status']=='ok' and not obs['view']['fallback'] else 'unavailable';assert r['status']==state;content=[dict(type='image',image=item['image'])]
        if state=='ok':
            path=run/'answer/views'/(item['question_id']+'_'+r['mode']+'.png')
            with Image.open(obs['view']['image'] if r['mode']=='N' else item['image']) as source,Image.open(path) as actual:
                wanted=ImageOps.pad(source.convert('RGB'),(512,512),method=Image.Resampling.LANCZOS,color=(32,32,32));assert np.array_equal(np.asarray(wanted),np.asarray(actual))
            assert sha256(path)==r['view_sha256'];content.append(dict(type='image',image=str(path)))
        else:assert r['view_sha256'] is None
        content.append(dict(type='text',text=PROMPT+item['question']+'\n附加视图状态：'+state));expected=[dict(role='user',content=content)];assert expected==r['history'];key=json.dumps(expected,sort_keys=True)
        if key not in encoded:encoded[key]=policy.batch(expected,FORCED_PREFIX)['input_ids'][0].tolist()
        raw=r['raw'];assert raw['input_ids']==encoded[key] and raw['generated_text']==proc.tokenizer.decode(raw['completion_ids'],skip_special_tokens=True) and raw['text']==FORCED_PREFIX+raw['generated_text'] and parse(raw['text'])==r['semantic_answer']
    gold={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};saved=json.loads((ART/'results.json').read_text());assembled=read_jsonl(ART/'assembled.jsonl');assembled_by={r['question_id']:r for r in assembled};assert len(assembled_by)==len(assembled)==520;results={};sentinel_answers=0
    for cohort in ('smoke','fit'):
        source=c['teachers'][cohort];old=Path(source['run']);assert sha256(old/'raw.jsonl')==source['raw_sha256'] and sha256(old/'config.json')==source['config_sha256'];teacher={(r['question_id'],r['mode']):r for r in read_jsonl(old/'raw.jsonl')};subset=read_jsonl(ART/(cohort+'.jsonl'));hits=defaultdict(list);answers_by=defaultdict(list);strict=[]
        for item in subset:
            q=item['question_id'];b=bybind[q];answer={m:parse(teacher[q,m]['raw']['text']) for m in ('D','T','O')};answer['OldO']=answer['O'];state=teacher[q,'T']['tool']['status']
            if b['rerun']:
                answer.update(N=parse(by[q,'N']['raw']['text']),O=parse(by[q,'O']['raw']['text']));state=by[q,'N']['status']
                if b['execution']['path'] in sentinels:
                    for new,oldmode in [('N','T'),('O','O')]:
                        assert by[q,new]['raw']['input_ids']==teacher[q,oldmode]['raw']['input_ids'] and answer[new]==teacher[q,oldmode]['semantic_answer'];sentinel_answers+=1
            else:answer['N']=answer['T']
            assert assembled_by[q]==dict(question_id=q,cohort=cohort,source_group=item['source_group'],answers=answer,new_generation=b['rerun'],changed=b['changed'],status=state)
            if state=='ok' and answer['N']==gold[q] and answer['T']!=gold[q] and answer['O']!=gold[q]:strict.append(q)
            for m,v in answer.items():hits[m].append(v==gold[q]);answers_by[m].append(v)
        metrics={}
        for m,values in hits.items():
            groups=defaultdict(list)
            for item,value in zip(subset,values):groups[item['source_group']].append(value)
            assert all(len(v)==2 for v in groups.values());metrics[m]=dict(correct=sum(values),pairs=sum(all(v) for v in groups.values()),format_errors=sum(v not in ('left','right','unknown') for v in answers_by[m]))
        transitions={m:dict(corrections=sum(n and not v for n,v in zip(hits['N'],hits[m])),harms=sum(v and not n for n,v in zip(hits['N'],hits[m]))) for m in ('D','T','O')}
        gate=metrics['N']['correct']>max(metrics[m]['correct'] for m in ('D','T','O')) and metrics['N']['pairs']>=max(metrics[m]['pairs'] for m in ('D','T','O')) and bool(strict)
        results[cohort]=dict(questions=len(subset),metrics=metrics,strict_opportunities=strict,repair_gate=gate,transitions=transitions);assert results[cohort]==saved['results'][cohort]
    assert saved['selected']==('PERSON_OWNER' if results['fit']['repair_gate'] else None)
    result=dict(status='passed',run=str(run),protocol_sha256=sha256(ART/'protocol.json'),script_sha256=sha256(__file__),actual_tool_executions=len(records),actual_backend_components=calls,backend_seconds=backend_seconds,availability_transitions=dict(availability),sentinel_tools=sentinel_count,sentinel_answers=sentinel_answers,new_answers=len(rows),unique_input_histories=len(encoded),reused_answer_branches=2*(520-sum(b['rerun'] for b in bindings)),results=results,autonomous_gain_proven=False,rl_entry=False,evidence_verified=False,seconds=time.perf_counter()-tick)
    write_json(ART/'audit.json',result);write_json(ART/'compact_manifest.json',dict(source_run=str(run),files=compact));write_json(ART/'resource_index.json',dict(source_run=str(run),controller=controller,teachers=c['teachers'],backend=p['backend'],answer_adapter=f['answer_adapter'],answer_lora_sha256=f['answer_lora_sha256'],git_tracked='protocol/inputs/jobs/bindings, compact real tool+answer raw, metrics/audit',transfer_required='NAS original executions, teacher runs, models, images and environment',regenerable='V3 and unmarked views from actual automatic geometry and original pixels',held_sources_unrun=36));print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);audit(parser.parse_args().run)
