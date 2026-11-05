"""Live typed-answer agent reproduction with actual route and on-demand tools.

Usage: python -m mirrorframe.answer_bandit_online prepare|run|report --output RUN.
Freezes the existing three adapters and 104 development questions; runtime reads
no gold, old answers or cached routing decisions. Controls share only the same
question's actual observation. Counts physical calls separately from deployments.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from . import answer_bandit as pilot
from . import decoupled_router as parent
from . import conservative_router as router
from .io import read_jsonl,write_json,write_jsonl,sha256
from .pipeline_resources import ROOT
from .pipeline_v1 import load_policy,available_gpu,OnlineTool
from .pipeline_training import named_hash
from .visual_sft_eval import checkpoint_identity
from .visual_training import claim_gpu

ART=ROOT/'artifacts/answer_bandit_online_v1'
PILOT_RUN=ROOT/'artifacts/runs/20261105T204422Z_pengxingchen-91_answer_bandit_v1'
NAMES={'Init':'default','RL':'rl','SFT':'sft'}


def adapter_parameters(model,name):
    return {n.replace('.'+name+'.','.default.'):v for n,v in model.named_parameters() if 'lora_' in n and '.'+name+'.' in n}


def switch(model,name):
    model.set_adapter(name)
    for value in model.parameters():value.requires_grad_(False)
    model.eval()


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('already frozen')
    p,f,c=pilot.protocol();audit=json.loads((pilot.ART/'audit.json').read_text())
    if audit['status']!='passed':raise ValueError('pilot audit incomplete')
    models={'Init':dict(adapter=f['answer_adapter'],lora_sha256=f['answer_lora_sha256'])}
    for arm in ('RL','SFT'):
        t=json.loads((PILOT_RUN/('train_'+arm)/'training.json').read_text());reload=json.loads((PILOT_RUN/('reload_'+arm)/'status.json').read_text())
        if not t['effective_update'] or reload['status']!='complete' or reload['max_logprob_error']>1e-5 or checkpoint_identity(t['adapter']['path'])!=t['adapter']:raise ValueError('missing/changed learned checkpoint')
        models[arm]=dict(adapter=t['adapter'],lora_sha256=t['final_lora_sha256'])
    ART.mkdir(exist_ok=True);write_jsonl(ART/'held.jsonl',read_jsonl(pilot.ART/'held.jsonl'));write_json(ART/'router.json',json.loads((pilot.ART/'router.json').read_text()))
    write_json(ART/'protocol.json',dict(version='answer_bandit_online_v1',pilot_protocol_sha256=sha256(pilot.ART/'protocol.json'),pilot_audit_sha256=sha256(pilot.ART/'audit.json'),models=models,
        files={n:sha256(ART/n) for n in ('held.jsonl','router.json')},sources={'answer_bandit_online.py':sha256(__file__)},questions=104,
        runtime='Control actual public feature forward -> fixed ridge decision -> if call, actual original V3 CPU backend -> per-model D/R/RO actual categorical forward. No replay lookup or old answer/route access during runtime.',
        adapters='one base, three exact FP32 LoRAs; current adapter frozen; all actual loaded/final hashes checked',
        observation_sharing='one actual tool call per selected question shared by six R/RO counterfactuals of three models; zero shared across questions; count physical calls and per-policy deployment demand separately',
        budget=dict(feature_forwards=104,answer_forwards=936,maximum_physical_tool_requests=104),
        comparison='same full previously exposed104 questions and final models, no tuning/subselection; independent audit against immutable replay inputs/probabilities/predictions afterwards',
        acceptance='online RL R correct strictly > own D and own RO, paired>=both; at least1 actual available autonomous call, no cache hits; all104 routes and936 semantic answers reproduce frozen pilot, feature/answer logprob differences<=1e-5; engineering pilot sampling/reward/nonzeroLoRA/update/reload audit passes. Development RL-readiness only; not RL superiority or independent generalization.',
        prior_rl_superiority_gate='pilot_gain_gate=false remains false; compare Init and SFT completely, never relabel that failure',
        uncertainty=dict(source_bootstrap=2000,seed=20261114),resume_supported=False,evidence_verified=False))
    return dict(status='frozen',sha256=sha256(ART/'protocol.json'))


def protocol():
    p,f,c=pilot.protocol();online=json.loads((ART/'protocol.json').read_text())
    if sha256(pilot.ART/'protocol.json')!=online['pilot_protocol_sha256'] or sha256(pilot.ART/'audit.json')!=online['pilot_audit_sha256']:raise ValueError('pilot changed')
    for n,h in online['files'].items():
        if sha256(ART/n)!=h:raise ValueError('input changed '+n)
    if sha256(__file__)!=online['sources']['answer_bandit_online.py']:raise ValueError('source changed')
    return p,f,online


def load_all(p,c):
    policy=load_policy(p,c['models']['Init']['adapter']['path']);model=policy.model
    for arm in ('RL','SFT'):
        name=NAMES[arm];model.add_adapter(name,copy.deepcopy(model.peft_config['default']))
        for n,value in model.named_parameters():
            if 'lora_' in n and '.'+name+'.' in n:value.data=value.data.float()
        model.load_adapter(c['models'][arm]['adapter']['path'],adapter_name=name,is_trainable=False)
    actual={arm:named_hash(adapter_parameters(model,name)) for arm,name in NAMES.items()}
    if any(actual[a]!=v['lora_sha256'] for a,v in c['models'].items()):raise ValueError('loaded adapter differs')
    switch(model,'default');return policy,actual


def run(output):
    import torch
    p,f,c=protocol();gpu=claim_gpu(available_gpu());out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    from .provenance import snapshot
    cfg=dict(host=os.uname().nodename,pid=os.getpid(),gpu=gpu,protocol_sha256=sha256(ART/'protocol.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),provenance=snapshot(out,p['model']),resume_supported=False)
    write_json(out/'config.json',cfg);completed=0;answers=0
    try:
        for model in c['models'].values():
            if checkpoint_identity(model['adapter']['path'])!=model['adapter']:raise ValueError('checkpoint missing or changed')
        policy,loaded=load_all(p,c);cfg['loaded_lora_sha256']=loaded;write_json(out/'config.json',cfg)
        provider=OnlineTool(p,out);head=json.loads((ART/'router.json').read_text());request_count=0
        with (out/'routes.jsonl').open('x') as route_stream,(out/'raw.jsonl').open('x') as raw_stream,(out/'events.jsonl').open('x') as events:
            def event(kind,q,**extra):
                record=dict(kind=kind,question_id=q,monotonic_seconds=time.monotonic(),**extra);events.write(json.dumps(record)+'\n');events.flush()
            for item in read_jsonl(ART/'held.jsonl'):
                q=item['question_id'];start=time.perf_counter()
                if sha256(item['image'])!=item['image_sha256']:raise ValueError('image changed')
                event('route_start',q);switch(policy.model,'default');feature=parent.extract(policy,item,out);decision=router.predict(head,feature['features']);event('decision',q,**decision)
                route=dict(question_id=q,source_group=item['source_group'],feature=feature,decision=decision);route_stream.write(json.dumps(route,ensure_ascii=False)+'\n');route_stream.flush()
                tool=None
                if decision['call']:
                    event('tool_request',q);tool=provider(item['image'],item['question']);request_count+=1;event('tool_result',q,status=tool['status'],actual_record=tool['actual_record'],actual_sha256=tool['actual_sha256'])
                    if tool['execution_mode']!='actual_on_demand' or tool['cache_hits']!=0:raise ValueError('not actual tool')
                for arm,name in NAMES.items():
                    switch(policy.model,name)
                    for mode in ('D','R','RO'):
                        selected='D' if mode=='D' or not decision['call'] else 'T' if mode=='R' else 'O';observation=tool if selected!='D' else None
                        h=parent.make_history(item,selected,observation,out);event('answer_start',q,arm=arm,mode=mode,selected=selected)
                        with torch.no_grad():_,record=pilot.forward(policy,h)
                        answer=pilot.SIDES[int(np.argmax(record['logprobs']))];event('answer_end',q,arm=arm,mode=mode)
                        row=dict(question_id=q,source_group=item['source_group'],arm=arm,mode=mode,selected=selected,decision=decision,history=h,tool=observation,record=record,semantic_answer=answer,output_kind='categorical_side_action',
                            deployment_feature_forwards=int(mode!='D'),deployment_tool_requests=int(selected!='D'),physical_observation_shared_with_same_question_controls=selected!='D',
                            deployment_recorded_seconds=record['seconds']+(feature['seconds'] if mode!='D' else 0.)+(tool['dispatch_seconds'] if selected!='D' else 0.),evidence_verified=False)
                        raw_stream.write(json.dumps(row,ensure_ascii=False)+'\n');raw_stream.flush();answers+=1
                completed+=1;event('question_end',q,wall_seconds=time.perf_counter()-start);write_json(out/'status.json',dict(status='running',completed_questions=completed,total_questions=104,answer_forwards=answers,physical_tool_requests=request_count))
        final={arm:named_hash(adapter_parameters(policy.model,name)) for arm,name in NAMES.items()}
        if final!=loaded:raise ValueError('adapter mutation')
        status=dict(status='complete',completed_questions=completed,answer_forwards=answers,physical_tool_requests=request_count,raw_sha256=sha256(out/'raw.jsonl'),routes_sha256=sha256(out/'routes.jsonl'),events_sha256=sha256(out/'events.jsonl'),final_lora_sha256=final,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));write_json(out/'status.json',status);return status
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',completed_questions=completed,answer_forwards=answers,error=repr(exc)));raise


def report(output):
    p,f,c=protocol();out=Path(output);status=json.loads((out/'status.json').read_text());rows=read_jsonl(out/'raw.jsonl');routes=read_jsonl(out/'routes.jsonl');items=read_jsonl(ART/'held.jsonl');by={(r['question_id'],r['arm'],r['mode']):r for r in rows}
    if status['status']!='complete' or sha256(out/'raw.jsonl')!=status['raw_sha256'] or len(by)!=len(rows) or len(rows)!=936 or len(routes)!=104:raise ValueError('incomplete online denominator')
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};metrics={};hits={}
    for arm in NAMES:
        for mode in ('D','R','RO'):
            values=np.array([int(by[r['question_id'],arm,mode]['semantic_answer']==labels[r['question_id']]) for r in items]);key=arm+'_'+mode;hits[key]=values
            metrics[key]=dict(correct=int(values.sum()),pairs=int(values.reshape(-1,2).prod(1).sum()),calls=sum(by[r['question_id'],arm,mode]['deployment_tool_requests'] for r in items),recorded_deployment_seconds=sum(by[r['question_id'],arm,mode]['deployment_recorded_seconds'] for r in items))
    unique={r['tool']['actual_record']:r['tool'] for r in rows if r['tool']};replay_routes={r['question_id']:r for r in read_jsonl(pilot.ART/'routes.jsonl')};feature_error=0.;decisions_same=True;answers_same=True;logprob_error=0.
    for r in routes:
        old=replay_routes[r['question_id']];feature_error=max(feature_error,float(np.max(np.abs(np.array(r['feature']['features'])-old['feature']['features']))));decisions_same&=r['decision']['call']==old['decision']['call']
    for arm in NAMES:
        old={(r['question_id'],r['mode']):r for r in read_jsonl(PILOT_RUN/('eval_'+arm)/'raw.jsonl')}
        for item in items:
            for mode in ('D','R','RO'):
                a=by[item['question_id'],arm,mode];b=old[item['question_id'],mode];answers_same&=a['semantic_answer']==b['semantic_answer'];logprob_error=max(logprob_error,float(np.max(np.abs(np.array(a['record']['logprobs'])-b['record']['logprobs']))))
    intervals={};rng=np.random.default_rng(20261114);bootstrap=rng.integers(0,52,size=(2000,52))
    for key in ('RL_D','RL_RO','Init_R','SFT_R'):
        a=hits['RL_R'].reshape(-1,2);b=hits[key].reshape(-1,2);q=(a-b).mean(1);paired=a.prod(1)-b.prod(1);intervals[key]=dict(question_gain=int((a-b).sum()),pair_gain=int(paired.sum()),question_delta_ci95=np.quantile(q[bootstrap].mean(1),[.025,.975]).tolist(),pair_delta_ci95=np.quantile(paired[bootstrap].mean(1),[.025,.975]).tolist())
    utility=all(metrics['RL_R']['correct']>metrics[k]['correct'] and metrics['RL_R']['pairs']>=metrics[k]['pairs'] for k in ('RL_D','RL_RO'));reproduction=decisions_same and answers_same and feature_error<=1e-5 and logprob_error<=1e-5
    result=dict(status='complete',metrics=metrics,source_bootstrap=intervals,physical_tool_requests=len(unique),physical_backend_component_calls=sum(t['current_backend_calls'] for t in unique.values()),available_tool_requests=sum(t['status']=='ok' for t in unique.values()),cache_hits=sum(t['cache_hits'] for t in unique.values()),reproduction=dict(decisions_same=bool(decisions_same),answers_same=bool(answers_same),feature_max_error=feature_error,logprob_max_error=logprob_error,passed=bool(reproduction)),online_agent_utility_gate=bool(utility),development_rl_readiness=bool(utility and reproduction and unique and any(t['status']=='ok' for t in unique.values()) and not any(t['cache_hits'] for t in unique.values())),prior_rl_superiority_gate=False,independent_generalization_proven=False,evidence_verified=False)
    write_json(ART/'results.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run','report']);parser.add_argument('--output');a=parser.parse_args();print(json.dumps(prepare() if a.action=='prepare' else globals()[a.action](a.output),ensure_ascii=False))
