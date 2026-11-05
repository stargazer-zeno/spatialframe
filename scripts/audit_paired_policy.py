#!/usr/bin/env python
"""Independently verify pair-reward optimization and sampled joint updates.

Usage: PYTHONPATH=src python scripts/audit_paired_policy.py --run RUN. NumPy
analytic Adam checks Torch training; Torch autograd checks sampled NumPy SGD.
Reconstructs tokens/pixels/features and archives compact immutable evidence.
"""
import argparse
import json
import math
import shutil
import time
from pathlib import Path
import numpy as np
from PIL import Image
from mirrorframe.paired_policy import ART,protocol,COLUMNS,COST,KL,STEPS
from mirrorframe import conservative_router as previous
from mirrorframe import decoupled_router as parent
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.pipeline_v1 import Policy,FORCED_PREFIX
from mirrorframe.single_turn_teacher import decision_history
from mirrorframe.relational_tool_probe import history as final_history
from mirrorframe.relational_grounding import canvas
from audit_conservative_router import independent_fit,parse


def score(h,feature):
    z=np.clip((np.asarray(feature)[COLUMNS]-np.asarray(h['mean']))/np.asarray(h['std']),-8,8)
    value=float(z@np.asarray(h['weight'])+h['bias']);prob=float(1/(1+np.exp(-np.clip(value,-60,60))))
    return dict(logit=value,probability=prob,call=value>0.)


def init(x,y):
    h=independent_fit(x,y,COLUMNS,.2)
    return dict(mean=h['mean'],std=h['std'],weight=(np.asarray(h['weight'])/.1).tolist(),bias=h['bias']/.1)


def numpy_train(x,direct,tool,h,arm):
    z=np.clip((x[:,COLUMNS]-h['mean'])/h['std'],-8,8);a=np.c_[z,np.ones(len(z))]
    y=tool-direct;theta=np.r_[h['weight'],h['bias']];start=a@theta;p0=1/(1+np.exp(-start))
    e0=direct+p0*y;marginal=y*(e0.reshape(-1,2)[:,::-1].ravel()+.25)-COST
    m=np.zeros(8);v=np.zeros(8);snapshots={0:dict(h)};logs=[]
    for step in range(1,401):
        logits=a@theta;p=1/(1+np.exp(-logits));expected=direct+p*y;paired=expected.reshape(-1,2)
        divergence=np.mean(p*(-np.logaddexp(0,-logits)+np.logaddexp(0,-start))+(1-p)*(-np.logaddexp(0,logits)+np.logaddexp(0,start)))
        if arm=='Utility':
            task=-np.mean(paired.prod(1)+.25*paired.sum(1)-COST*p.reshape(-1,2).sum(1))
            delta=-2*(y*(paired[:,::-1].ravel()+.25)-COST)*p*(1-p)
        else:
            task=np.mean(np.abs(marginal)*(np.logaddexp(0,logits)-(marginal>0)*logits))
            delta=np.abs(marginal)*(p-(marginal>0))
        delta+=KL*p*(1-p)*(logits-start);gradient=a.T@delta/len(a);norm=float(np.linalg.norm(gradient));gradient*=min(1.,1/(norm+1e-6))
        m=.9*m+.1*gradient;v=.999*v+.001*gradient**2
        theta-=.01*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        logs.append(dict(step=step,loss=float(task+KL*divergence),task=float(task),kl=float(divergence),gradient_norm=norm))
        if step in STEPS:snapshots[step]=dict(h,weight=theta[:-1].tolist(),bias=float(theta[-1]))
    return snapshots,logs


def check_fit(p,c):
    assert sha256(previous.COLLECT/'raw.jsonl')==c['fit_raw_sha256']
    assert sha256(previous.ART/'folds.jsonl')==c['folds_sha256']
    items=read_jsonl(parent.ART/'fit.jsonl');by={(r['question_id'],r['mode']):r for r in read_jsonl(previous.COLLECT/'raw.jsonl')}
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    x=np.array([by[r['question_id'],'D']['feature']['features'] for r in items]);d=np.array([by[r['question_id'],'D']['semantic_answer']==labels[r['question_id']] for r in items],dtype=int)
    t=np.array([by[r['question_id'],'T']['semantic_answer']==labels[r['question_id']] for r in items],dtype=int);y=t-d
    folds=np.array([r['fold'] for r in read_jsonl(previous.ART/'folds.jsonl')]);saved_oof={(r['arm'],r['step']):r['probabilities'] for r in read_jsonl(ART/'oof.jsonl')}
    saved_logs={(r['fold'],r['arm'],r['step']):r for r in read_jsonl(ART/'cv_steps.jsonl')};training=json.loads((ART/'training.json').read_text());max_error=0.;log_error=0.;oof={key:np.zeros(len(x)) for key in saved_oof}
    for fold in range(5):
        for arm in ('Utility','Supervised'):
            snapshots,logs=numpy_train(x[folds!=fold],d[folds!=fold],t[folds!=fold],init(x[folds!=fold],y[folds!=fold]),arm)
            for r in logs:
                old=saved_logs[fold,arm,r['step']]
                log_error=max(log_error,max(abs(r[k]-old[k]) for k in ('loss','task','kl','gradient_norm')))
            for step,h in snapshots.items():oof[arm,step][folds==fold]=[score(h,v)['probability'] for v in x[folds==fold]]
    selected={}
    for arm in ('Utility','Supervised'):
        candidates=[]
        for step in STEPS:
            probs=oof[arm,step];max_error=max(max_error,float(np.max(np.abs(probs-saved_oof[arm,step]))));calls=probs>.5;result=d+calls*y
            candidates.append(dict(step=step,gain=int((result-d).sum()),pair_gain=int(np.prod(result.reshape(-1,2),axis=1).sum()-np.prod(d.reshape(-1,2),axis=1).sum()),calls=int(calls.sum()),fold_gains=[int((result-d)[folds==k].sum()) for k in range(5)]))
        assert candidates==training['candidates'][arm]
        eligible=[r for r in candidates if r['gain']>0 and r['pair_gain']>=0 and sum(g>=0 for g in r['fold_gains'])>=4]
        selected[arm]=max(eligible,key=lambda r:(r['pair_gain'],r['gain'],-r['calls'],-r['step']))['step'] if eligible else 0
        assert selected[arm]==training['selected'][arm]
        snapshots,logs=numpy_train(x,d,t,init(x,y),arm)
        for step,h in snapshots.items():
            stored=json.loads((ART/'heads'/(arm+'_step'+str(step)+'.json')).read_text())
            max_error=max(max_error,float(np.max(np.abs(np.r_[h['weight'],h['bias']]-np.r_[stored['weight'],stored['bias']]))))
        saved=read_jsonl(ART/'heads'/(arm+'_steps.jsonl'))
        for a,b in zip(logs,saved):log_error=max(log_error,max(abs(a[k]-b[k]) for k in ('loss','task','kl','gradient_norm')))
        head=json.loads((ART/'heads'/(arm+'.json')).read_text());h=snapshots[selected[arm]]
        max_error=max(max_error,float(np.max(np.abs(np.r_[head['weight'],head['bias']]-np.r_[h['weight'],h['bias']]))))
        assert sha256(ART/'heads'/(arm+'.json'))==training['head_sha256'][arm]
    assert max_error<1e-10 and log_error<1e-10
    diagnostic={}
    for arm in ('Utility','Supervised'):
        diagnostic[arm]=[]
        for step in STEPS:
            probability=oof[arm,step];expected=d+probability*y;paired=expected.reshape(-1,2)
            diagnostic[arm].append(dict(step=step,expected_correct=float(expected.sum()),expected_pairs=float(paired.prod(1).sum()),expected_calls=float(probability.sum()),
                expected_source_reward=float((paired.prod(1)+.25*paired.sum(1)-COST*probability.reshape(-1,2).sum(1)).mean()),
                fold_expected_question_gains=[float((expected-d)[folds==k].sum()) for k in range(5)]))
    oracle=np.maximum(d,t)
    opportunities=dict(direct_correct=int(d.sum()),direct_pairs=int(d.reshape(-1,2).prod(1).sum()),counterfactual_oracle_correct=int(oracle.sum()),counterfactual_oracle_pairs=int(oracle.reshape(-1,2).prod(1).sum()),
        oracle_is_not_a_policy=True)
    return dict(stochastic_oof_diagnostic=diagnostic,diagnostic_is_posthoc_and_does_not_change_selection=True,train_opportunity_upper_bound=opportunities,status='passed',oof_and_head_max_error=max_error,optimizer_log_max_error=log_error,selected=selected,fold_questions=len(x),fold_sources=len(x)//2,
        utility_and_supervised_steps_each=400,fit_nonzero_gain_questions=int(np.count_nonzero(y)))


def audit(run):
    import torch
    import torch.nn.functional as F
    from transformers import AutoProcessor
    torch.set_num_threads(4);tick=time.perf_counter();p,f,c=protocol();run=Path(run).resolve();controller=json.loads((run/'controller.json').read_text())
    assert controller['status']=='complete' and [r['stage'] for r in controller['stages']]==['smoke','reload'] and all(r['exit_code']==0 for r in controller['stages'])
    assert controller['evaluation_status']=='not_run_identical_selected_policies'
    heads={a:json.loads((ART/'heads'/(a+'.json')).read_text()) for a in ('Init','Utility','Supervised')}
    assert all(heads[a][k]==heads['Init'][k] for a in heads for k in ('weight','bias','mean','std'))
    assert not (run/'evaluate').exists() and not (run/'live').exists()
    fitted=check_fit(p,c);out=run/'smoke';status=json.loads((out/'status.json').read_text());cfg=json.loads((out/'config.json').read_text())
    assert status['status']=='complete' and status['raw_sha256']==sha256(out/'raw.jsonl')
    assert cfg['loaded_lora_sha256']==status['final_lora_sha256']==f['answer_lora_sha256']
    assert cfg['protocol_sha256']==sha256(ART/'protocol.json') and cfg['training_sha256']==sha256(ART/'training.json')
    for name,h in c['sources'].items():assert cfg['provenance']['source_sha256'][name]==h
    for name,h in f['sources'].items():assert cfg['provenance']['source_sha256'][name]==h
    items=read_jsonl(ART/'smoke.jsonl');rows=read_jsonl(out/'raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows}
    assert len(rows)==len(by)==64 and [(r['question_id'],r['mode']) for r in rows]==[(i['question_id'],m) for i in items for m in ('SAMPLE0','SAMPLE1')]
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144;policy=Policy(None,processor)
    projection=np.load(parent.ART/'projection.npy');encoded={};rng=np.random.default_rng(20261109);calls=available=correct=0
    for item in items:
        q=item['question_id'];feat=by[q,'SAMPLE0']['feature'];assert sha256(item['image'])==item['image_sha256']
        assert feat['history']==decision_history(item) and feat['forced_prefix']==FORCED_PREFIX
        assert feat['input_ids']==policy.batch(decision_history(item),FORCED_PREFIX)['input_ids'][0].tolist()
        assert sha256(feat['hidden_path'])==feat['hidden_sha256']
        hidden=np.load(feat['hidden_path']).astype(np.float64);hidden/=max(np.linalg.norm(hidden),1e-12);logits=np.asarray(feat['side_logits']);prob=np.exp(logits-logits.max());prob/=prob.sum()
        vector=np.r_[hidden@projection,prob,np.exp(logits-feat['log_normalizer']).sum(),-(prob*np.log(np.maximum(prob,1e-30))).sum(),float('画面' in item['question']),float('其自身' in item['question'] or '身体' in item['question'])]
        assert np.max(np.abs(vector-feat['features']))<1e-12
        for mode in ('SAMPLE0','SAMPLE1'):
            r=by[q,mode];assert r['feature']==feat
            scores={a:score(h,vector) for a,h in heads.items()};assert r['scores']==scores
            value=float(rng.random());prob=scores['Utility']['probability'];action=value<prob;selected='T' if action else 'D'
            assert r['sample']==dict(uniform=value,action=int(action),probability=prob,log_probability=math.log(prob if action else 1-prob)) and r['selected']==selected
            if selected=='D':assert r['tool'] is None;expected=decision_history(item)
            else:
                calls+=1;tool=r['tool'];view=None
                if tool['status']=='ok':
                    available+=1;assert sha256(tool['view_path'])==tool['view_sha256'];view=str(out/'views'/(q+'_T.png'))
                    with Image.open(tool['view_path']) as im,Image.open(view) as actual:assert np.array_equal(np.asarray(canvas(im)),np.asarray(actual))
                expected=final_history(item,'V3',view,tool['status'])
            assert r['history']==expected;key=json.dumps(expected,sort_keys=True)
            if key not in encoded:encoded[key]=policy.batch(expected,FORCED_PREFIX)['input_ids'][0].tolist()
            raw=r['raw'];assert raw['input_ids']==encoded[key] and raw['forced_prefix']==FORCED_PREFIX
            assert raw['generated_text']==processor.tokenizer.decode(raw['completion_ids'],skip_special_tokens=True)
            assert raw['text']==FORCED_PREFIX+raw['generated_text'] and raw['generated_tokens']==len(raw['completion_ids'])<=256
            assert parse(raw['text'])==r['semantic_answer'];correct+=int(r['semantic_answer']==labels[q])
    # Independent Torch log-probability gradient for the real sampled actions.
    head=heads['Utility'];z=np.array([np.r_[np.clip((np.asarray(r['feature']['features'])[COLUMNS]-head['mean'])/head['std'],-8,8),1.] for r in rows])
    actions=np.array([r['sample']['action'] for r in rows]);correctness=np.array([float(parse(r['raw']['text'])==labels[r['question_id']]) for r in rows])
    rewards=np.zeros(len(rows));advantages=np.zeros(len(rows));accuracy_disagreements=0
    for i in range(0,len(rows),4):
        assert len({r['pair_id'] for r in rows[i:i+4]})==1
        correct_group=correctness[i:i+4];action_group=actions[i:i+4]
        scores=np.array([correct_group[j]*correct_group[j+2]+.25*(correct_group[j]+correct_group[j+2]) for j in (0,1)])
        joint=scores-COST*np.array([action_group[j]+action_group[j+2] for j in (0,1)])
        rewards[i:i+4]=np.tile(joint,2);advantages[i:i+4]=np.tile(joint-joint[::-1],2)
        accuracy_disagreements+=int(scores[0]!=scores[1])
    theta=torch.tensor(np.r_[head['weight'],head['bias']],dtype=torch.float64,requires_grad=True)
    logits=torch.tensor(z)@theta;logp=-F.binary_cross_entropy_with_logits(logits,torch.tensor(actions,dtype=torch.float64),reduction='none')
    loss=-(torch.tensor(advantages)*logp).sum()/(len(rows)/2);loss.backward();gradient=theta.grad.numpy();norm=float(np.linalg.norm(gradient))
    updated=theta.detach().numpy()-.05*gradient/max(1.,norm);saved=json.loads((out/'sampled_head.json').read_text());info=json.loads((out/'update.json').read_text())
    gradient_error=float(np.max(np.abs(gradient-info['gradient'])));update_error=float(np.max(np.abs(updated-np.r_[saved['weight'],saved['bias']])))
    assert gradient_error<1e-12 and update_error<1e-12 and info['parameter_l1_change']>0
    for i,(r,entry) in enumerate(zip(rows,info['records'])):
        assert entry['reward']==rewards[i] and entry['advantage']==advantages[i] and entry['action']==actions[i]
        assert abs(entry['log_probability']-float(logp[i].detach()))<1e-12
    expected=json.loads((out/'reload_expected.json').read_text());assert expected==[score(saved,r['feature']['features']) for r in rows]
    reload_status=json.loads((run/'reload/status.json').read_text());assert reload_status['status']=='complete' and reload_status['saved_head_sha256']==sha256(out/'sampled_head.json') and reload_status['pid']!=cfg['pid']
    compact={}
    for stage,names in [('smoke',['config.json','status.json','raw.jsonl','sampled_head.json','update.json','reload_expected.json']),('reload',['status.json'])]:
        for name in names:
            source=run/stage/name;dest=ART/'completed'/stage/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert sha256(dest)==sha256(source)
            else:shutil.copyfile(source,dest)
            compact[str(dest.relative_to(ART))]=sha256(dest)
    result=dict(status='passed',run=str(run),protocol_sha256=sha256(ART/'protocol.json'),script_sha256=sha256(__file__),source_commit=cfg['source_commit'],fit_audit=fitted,
        actual_generated_answers=len(rows),feature_forwards=len(items),unique_histories=len(encoded),sampled_calls=calls,available_cached_views=available,sampled_correct=correct,
        accuracy_disagreement_pairs=accuracy_disagreements,
        sampled_gradient_norm=norm,sampled_parameter_l1_change=info['parameter_l1_change'],gradient_independent_max_error=gradient_error,update_independent_max_error=update_error,
        separate_process_reload_exact=True,evaluation_status=controller['evaluation_status'],reserved_sources_unrun=36,
        development_gain_gate=False,engineering_sampling_update_reload_passed=True,goal_complete=False,evidence_verified=False,seconds=time.perf_counter()-tick)
    write_json(ART/'audit.json',result);write_json(ART/'compact_manifest.json',dict(source_run=str(run),files=compact))
    write_json(ART/'resource_index.json',dict(source_run=str(run),controller=controller,answer_adapter=f['answer_adapter'],answer_lora_sha256=f['answer_lora_sha256'],
        git_tracked='protocol/bindings/folds-reference/optimizer/OOF/heads; compact actual smoke/update/reload and audit',
        transfer_required='NAS original hidden vectors, frozen Control weights, image/tool views, full source_snapshot and environment',
        regenerable='derived views and CPU reports from bound raw inputs; deterministic head replay is reconstruction, not lost checkpoint resume',
        evaluation='reserved72/calibration106/actual-online16 NOT RUN: selected policies identical; no new held outcomes',evidence_verified=False))
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);audit(parser.parse_args().run)
