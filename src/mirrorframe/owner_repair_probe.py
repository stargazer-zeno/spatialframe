"""Frozen training-only counterfactual probe of person-type owner selection.

Usage: python -m mirrorframe.owner_repair_probe prepare|locate|answer|report
--output RUN. Preparation uses public automatic proposals, never gold/answers,
to select changed executions plus deterministic unchanged sentinels. CPU tools
are actually rerun; unchanged branches retain hash-bound real prior answers.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from PIL import Image
from . import decoupled_router as parent
from .conservative_router import COLLECT
from .person_owner import person_candidate,PersonOwnerLocator,PERSON_WORDS
from .fixed_tools import choose
from .query_repair_v3 import adapt
from .visual_assistance import render
from .relational_grounding import canvas
from .relational_tool_probe import history
from .io import read_jsonl,write_json,write_jsonl,sha256
from .pipeline_resources import ROOT,ART as INPUTS,exact_key
from .pipeline_v1 import available_gpu,load_policy,FORCED_PREFIX
from .pipeline_training import named_hash
from .visual_training import claim_gpu
from .trajectory_dialogue import parse_action

ART=ROOT/'artifacts/owner_repair_probe_v1'


def select(candidates,size,direction):
    try:return choose(candidates,*size,direction),None
    except ValueError as exc:return None,str(exc)


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('frozen')
    p,f=parent.protocol();manifest=json.loads((INPUTS/'replay_manifest.json').read_text());ART.mkdir(exist_ok=True);bindings=[];teachers={};sentinels=[]
    for cohort,old in [('fit',COLLECT),('smoke',COLLECT.parent/'smoke')]:
        items=read_jsonl(parent.ART/(cohort+'.jsonl'));write_jsonl(ART/(cohort+'.jsonl'),items)
        status=json.loads((old/'status.json').read_text())
        if status['status']!='complete' or status['raw_sha256']!=sha256(old/'raw.jsonl'):raise ValueError('teacher incomplete')
        teachers[cohort]=dict(run=str(old),raw_sha256=sha256(old/'raw.jsonl'),config_sha256=sha256(old/'config.json'))
        seen=set();unchanged=[]
        for r in items:
            e=manifest[exact_key(r['image_sha256'],r['question'],p['backend'])]
            if sha256(e['path'])!=e['sha256'] or sha256(r['image'])!=r['image_sha256']:raise ValueError('input changed')
            saved=json.loads(Path(e['path']).read_text());t=saved['tool']
            if saved['image_sha256']!=r['image_sha256'] or adapt(saved['executed_question'])!=adapt(r['question']):raise ValueError('query identity differs')
            owner=next((v for v in t['calls'] if v['tool']=='locate_owner'),None);oldchoice=t.get('selected_owner');newchoice=oldchoice;error=None
            if owner and 'candidates' in owner:
                with Image.open(r['image']) as im:size=im.size
                direction=t['queries']['direction'];reconstructed,_=select(owner['candidates'],size,direction)
                if reconstructed!=oldchoice:raise ValueError('old selection not reproduced')
                newchoice,error=select([v for v in owner['candidates'] if person_candidate(v)],size,direction)
            changed=newchoice!=oldchoice
            b=dict(question_id=r['question_id'],source_group=r['source_group'],cohort=cohort,execution=e,changed=changed,expected_owner=newchoice,expected_error=error,old_status=t['status'])
            bindings.append(b)
            if e['path'] not in seen:
                seen.add(e['path'])
                if not changed and t['status']=='ok':unchanged.append(e['path'])
        sentinels.extend(unchanged[:2])
    for b in bindings:b['rerun']=b['changed'] or b['execution']['path'] in sentinels
    jobs=[];seen=set()
    for b in bindings:
        if b['rerun'] and b['execution']['path'] not in seen:jobs.append(b);seen.add(b['execution']['path'])
    if len(jobs)>64:raise ValueError('public impact exceeds64-source budget; no inference launched')
    write_jsonl(ART/'bindings.jsonl',bindings);write_jsonl(ART/'jobs.jsonl',jobs)
    write_json(ART/'protocol.json',dict(version='owner_repair_probe_v1',parent_protocol_sha256=sha256(parent.ART/'protocol.json'),
        files={n:sha256(ART/n) for n in ('fit.jsonl','smoke.jsonl','bindings.jsonl','jobs.jsonl')},teachers=teachers,
        sources={n:sha256(ROOT/'src/mirrorframe'/n) for n in ('person_owner.py','owner_repair_probe.py')},person_words=sorted(PERSON_WORDS),
        selection='all512 frozen fit and8 smoke; actual rerun iff public filtered owner differs, plus first2 unchanged available executions per cohort; no gold/answer-dependent selection',
        budget=dict(max_tool_sources=64,actual_tool_sources=len(jobs),new_answers=2*sum(b['rerun'] for b in bindings)),
        controls='same frozen Control, old D/T/O hash-bound; repaired V3 N and own availability-matched O with identical canonical prompt; unchanged executions reuse exact old T/O',
        gate='fit N strictly greater correct than old T and own O and D; paired>=all3; >=1 available N-correct/oldT-and-ownO-wrong opportunity. This is a tool repair gate, not autonomous/RL entry.',
        sources_exposure='historical train only; no reserved36/calibration/dev',resume_supported=False,evidence_verified=False))
    return dict(status='frozen',jobs=len(jobs),changed_questions=sum(b['changed'] for b in bindings),new_answers=2*sum(b['rerun'] for b in bindings),protocol_sha256=sha256(ART/'protocol.json'))


def protocol():
    p,f=parent.protocol();c=json.loads((ART/'protocol.json').read_text())
    if c['parent_protocol_sha256']!=sha256(parent.ART/'protocol.json'):raise ValueError('parent changed')
    for n,h in c['files'].items():
        if sha256(ART/n)!=h:raise ValueError('input changed '+n)
    for n,h in c['sources'].items():
        if sha256(ROOT/'src/mirrorframe'/n)!=h:raise ValueError('source changed '+n)
    return p,f,c


def setup(output,action,p,c):
    from .provenance import snapshot
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=dict(action=action,host=os.uname().nodename,pid=os.getpid(),protocol_sha256=sha256(ART/'protocol.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),provenance=snapshot(out,p['model']))
    write_json(out/'config.json',cfg);return out,cfg


def locate(output):
    p,f,c=protocol();out,cfg=setup(output,'locate',p,c);count=0
    try:
        if sha256(p['backend']['pose']['path'])!=p['backend']['pose']['sha256']:raise ValueError('pose changed')
        locator=PersonOwnerLocator(p['backend']['grounding'],p['backend']['pose']['path']);items={r['question_id']:r for name in ('fit','smoke') for r in read_jsonl(ART/(name+'.jsonl'))}
        with (out/'raw.jsonl').open('x') as stream:
            for job in read_jsonl(ART/'jobs.jsonl'):
                r=items[job['question_id']];e=job['execution']
                if sha256(e['path'])!=e['sha256'] or sha256(r['image'])!=r['image_sha256']:raise ValueError('input changed')
                old=json.loads(Path(e['path']).read_text())
                with Image.open(r['image']) as im:
                    result=locator(im.convert('RGB'),r['question'])
                    # Detector output is deterministic on the same CPU/backend; no repaired proposals.
                    original=next(v['candidates'] for v in old['tool']['calls'] if v['tool']=='locate_owner')
                    actual=result['owner_filter']['trace'][0]['all_candidates']
                    if len(original)!=len(actual) or any(a['label']!=b['label'] or not np.allclose(a['box']+[a['score']],b['box']+[b['score']],atol=1e-5,rtol=0) for a,b in zip(original,actual)):raise ValueError('fresh owner proposals differ')
                    if result.get('selected_owner')!=job['expected_owner']:raise ValueError('filtered choice differs')
                    view=render(im.convert('RGB'),result,'V3',out/'views'/(str(count)+'.png'))
                row=dict(job=job,image=r['image'],image_sha256=r['image_sha256'],question=r['question'],tool=result,view=view,evidence_verified=False)
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();count+=1;write_json(out/'status.json',dict(status='running',completed=count,total=c['budget']['actual_tool_sources']))
        status=dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl'),finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));write_json(out/'status.json',status);return status
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc)));raise


def answer(output):
    p,f,c=protocol();gpu=claim_gpu(available_gpu());out,cfg=setup(output,'answer',p,c);count=0
    try:
        source=out.parent/'locate';status=json.loads((source/'status.json').read_text())
        if status['status']!='complete' or status['raw_sha256']!=sha256(source/'raw.jsonl'):raise ValueError('tools incomplete')
        observations={r['job']['execution']['path']:r for r in read_jsonl(source/'raw.jsonl')};bindings={r['question_id']:r for r in read_jsonl(ART/'bindings.jsonl')}
        oldcfg=json.loads((Path(c['teachers']['fit']['run'])/'config.json').read_text())
        if sha256(Path(c['teachers']['fit']['run'])/'config.json')!=c['teachers']['fit']['config_sha256']:raise ValueError('teacher config changed')
        for n in ('torch','transformers','peft','tokenizers','Pillow'):
            if cfg['provenance']['packages'][n]!=oldcfg['provenance']['packages'][n]:raise ValueError('package changed')
        if cfg['provenance']['model_metadata_sha256']!=oldcfg['provenance']['model_metadata_sha256']:raise ValueError('base metadata changed')
        policy=load_policy(p,f['answer_adapter']['path']);actual=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if actual!=f['answer_lora_sha256']:raise ValueError('adapter changed')
        cfg.update(gpu=gpu,loaded_lora_sha256=actual);write_json(out/'config.json',cfg)
        with (out/'raw.jsonl').open('x') as stream:
            for cohort in ('smoke','fit'):
                for item in read_jsonl(ART/(cohort+'.jsonl')):
                    b=bindings[item['question_id']]
                    if not b['rerun']:continue
                    obs=observations[b['execution']['path']];tool=obs['tool'];ok=tool['status']=='ok' and not obs['view']['fallback'];state='ok' if ok else 'unavailable'
                    if sha256(item['image'])!=item['image_sha256'] or sha256(obs['view']['image'])!=obs['view']['image_sha256']:raise ValueError('pixels changed')
                    for mode in ('N','O'):
                        view=None
                        if ok:
                            path=out/'views'/(item['question_id']+'_'+mode+'.png');path.parent.mkdir(exist_ok=True)
                            with Image.open(obs['view']['image'] if mode=='N' else item['image']) as im:canvas(im).save(path)
                            view=str(path)
                        h=history(item,'V3',view,state);raw=policy.generate(h,256,FORCED_PREFIX);parsed,error=parse_action(raw['text'])
                        row=dict(question_id=item['question_id'],cohort=cohort,source_group=item['source_group'],mode=mode,status=state,execution_path=b['execution']['path'],history=h,raw=raw,semantic_answer=parsed.get('semantic_answer') if parsed else None,reason=error,view_sha256=sha256(view) if view else None,evidence_verified=False)
                        stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();count+=1;write_json(out/'status.json',dict(status='running',completed=count,total=c['budget']['new_answers']))
        final=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if final!=actual:raise ValueError('model mutated')
        status=dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl'),final_lora_sha256=final,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));write_json(out/'status.json',status);return status
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc)));raise


def report(output):
    p,f,c=protocol();run=Path(output);raw=run/'answer/raw.jsonl';status=json.loads((raw.parent/'status.json').read_text())
    if status['status']!='complete' or status['raw_sha256']!=sha256(raw):raise ValueError('answers incomplete')
    rows=read_jsonl(raw);by={(r['question_id'],r['mode']):r for r in rows};bindings={r['question_id']:r for r in read_jsonl(ART/'bindings.jsonl')};labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};results={}
    if len(by)!=len(rows) or len(rows)!=c['budget']['new_answers']:raise ValueError('denominator')
    assembled=[]
    for cohort in ('smoke','fit'):
        source=c['teachers'][cohort];old=Path(source['run'])/'raw.jsonl'
        if sha256(old)!=source['raw_sha256']:raise ValueError('teacher changed')
        teachers={(r['question_id'],r['mode']):r for r in read_jsonl(old)};items=read_jsonl(ART/(cohort+'.jsonl'));hits=defaultdict(list);preds=defaultdict(list);strict=[]
        for item in items:
            q=item['question_id'];b=bindings[q];answers={m:teachers[q,m]['semantic_answer'] for m in ('D','T','O')};answers['OldO']=answers['O']
            if b['rerun']:answers.update(N=by[q,'N']['semantic_answer'],O=by[q,'O']['semantic_answer']);state=by[q,'N']['status']
            else:answers['N']=answers['T'];state=teachers[q,'T']['tool']['status']
            if state=='ok' and answers['N']==labels[q] and answers['T']!=labels[q] and answers['O']!=labels[q]:strict.append(q)
            for mode,a in answers.items():hits[mode].append(a==labels[q]);preds[mode].append(a)
            assembled.append(dict(question_id=q,cohort=cohort,source_group=item['source_group'],answers=answers,new_generation=b['rerun'],changed=b['changed'],status=state))
        metrics={m:dict(correct=sum(v),pairs=sum(all(v[i:i+2]) for i in range(0,len(v),2)),format_errors=sum(a not in ('left','right','unknown') for a in preds[m])) for m,v in hits.items()}
        gate=metrics['N']['correct']>max(metrics[m]['correct'] for m in ('D','T','O')) and metrics['N']['pairs']>=max(metrics[m]['pairs'] for m in ('D','T','O')) and bool(strict)
        transitions={m:dict(corrections=sum(n and not o for n,o in zip(hits['N'],hits[m])),harms=sum(o and not n for n,o in zip(hits['N'],hits[m]))) for m in ('D','T','O')}
        results[cohort]=dict(questions=len(items),metrics=metrics,strict_opportunities=strict,repair_gate=gate,transitions=transitions)
    write_jsonl(ART/'assembled.jsonl',assembled)
    result=dict(status='complete',results=results,new_answers=len(rows),selected='PERSON_OWNER' if results['fit']['repair_gate'] else None,autonomous_gain_proven=False,rl_entry=False,evidence_verified=False);write_json(ART/'results.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','locate','answer','report']);parser.add_argument('--output');a=parser.parse_args()
    print(json.dumps(prepare() if a.action=='prepare' else globals()[a.action](a.output),ensure_ascii=False))
