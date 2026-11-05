#!/usr/bin/env python
"""Independently audit observed-state forwards and source-fold verifier fitting.

Usage: PYTHONPATH=src python scripts/audit_posttool_verifier.py --run RUN.
Rebuilds tokens/pixels, independently derives confidence and SVD ridge choices,
archives compact evidence, and explicitly leaves held/online/RL uncompleted.
"""
import argparse
from collections import defaultdict
import json
import shutil
import time
from pathlib import Path
import numpy as np
from PIL import Image
from mirrorframe.posttool_verifier import ART,protocol
from mirrorframe import conservative_router as anchor
from mirrorframe import decoupled_router as parent
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.pipeline_v1 import Policy,FORCED_PREFIX
from mirrorframe.relational_tool_probe import history as final_history
from mirrorframe.relational_grounding import canvas
from audit_decoupled_router import parse


def public_features(d,s,status,question):
    values=[]
    for state in (d,s):
        l=np.asarray(state['side_logits']);prob=np.exp(l-l.max());prob/=prob.sum()
        name=state['semantic_answer'];q=prob[('left','right','unknown').index(name)] if name in ('left','right','unknown') else 0.
        q=min(max(float(q),1e-6),1-1e-6);values.append((np.log(q)-np.log1p(-q),float(np.exp(l-state['log_normalizer']).sum())))
    return np.array([values[1][0]-values[0][0],np.log(max(values[1][1],1e-30))-np.log(max(values[0][1],1e-30)),float(status=='ok'),float('其自身' in question or '身体' in question)])


def svd_head(x,y,mask,columns,penalty):
    values=x[mask][:,columns];target=y[mask]
    if len(values)==0:return dict(columns=columns,mean=np.zeros(len(columns)),std=np.ones(len(columns)),weight=np.zeros(len(columns)),bias=0.)
    mean=values.mean(0);std=np.maximum(values.std(0),1e-6);z=np.clip((values-mean)/std,-8,8);a=np.c_[z,np.ones(len(z))]
    regularizer=np.diag([np.sqrt(len(z)*penalty)]*len(columns)+[0.])
    w=np.linalg.lstsq(np.r_[a,regularizer],np.r_[target,np.zeros(len(columns)+1)],rcond=None)[0]
    return dict(columns=columns,mean=mean,std=std,weight=w[:-1],bias=float(w[-1]))


def scores(head,x,direct,second):
    values=np.clip((x[:,head['columns']]-head['mean'])/head['std'],-8,8)@head['weight']+head['bias']
    return np.where(np.asarray(direct)==np.asarray(second),0.,values)


def tally(selected,d,s,folds,items):
    result=np.where(selected,s,d);groups=defaultdict(list)
    for item,value in zip(items,result):groups[item['source_group']].append(bool(value))
    return dict(correct=int(result.sum()),pairs=sum(all(v) for v in groups.values()),selected_second=int(np.sum(selected)),fold_gains=[int((result-d)[folds==k].sum()) for k in range(5)])


def audit(run):
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(4);tick=time.perf_counter();p,f,c=protocol();run=Path(run).resolve();controller=json.loads((run/'controller.json').read_text())
    assert controller['status']=='complete' and [s['stage'] for s in controller['stages']]==['smoke','collect','fit'] and all(s['exit_code']==0 for s in controller['stages'])
    processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True);processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144
    policy=Policy(None,processor);encoded={};all_by={};teacher_by={};compact={};mismatches=[];feature_error=0.;forward_seconds={}
    for stage,cohort in [('smoke','smoke'),('collect','fit')]:
        out=run/stage;source=c['teachers'][cohort];oldrun=Path(source['run']);config=json.loads((out/'config.json').read_text());status=json.loads((out/'status.json').read_text())
        assert status['status']=='complete' and status['raw_sha256']==sha256(out/'raw.jsonl') and status['new_answer_generations']==0
        assert config['loaded_lora_sha256']==status['final_lora_sha256']==f['answer_lora_sha256']
        assert config['protocol_sha256']==sha256(ART/'protocol.json') and config['teacher']==source
        for name,digest in c['sources'].items():assert config['provenance']['source_sha256'][name]==digest
        for name,digest in f['sources'].items():assert config['provenance']['source_sha256'][name]==digest
        assert sha256(oldrun/'raw.jsonl')==source['raw_sha256'] and sha256(oldrun/'config.json')==source['config_sha256']
        teacher={(r['question_id'],r['mode']):r for r in read_jsonl(oldrun/'raw.jsonl')};rows=read_jsonl(out/'raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows};items=read_jsonl(ART/(cohort+'.jsonl'))
        assert len(by)==len(rows)==2*len(items) and set(by)=={(i['question_id'],mode) for i in items for mode in ('T','O')}
        stage_mismatch=[]
        for item in items:
            q=item['question_id'];d=teacher[q,'D'];df=d['feature']
            direct=dict(side_logits=df['side_logits'],log_normalizer=df['log_normalizer'],semantic_answer=parse(d['raw']['text']))
            assert direct['semantic_answer']==d['semantic_answer'] and sha256(item['image'])==item['image_sha256']
            for mode in ('T','O'):
                r=by[q,mode];old=teacher[q,mode];feature=r['feature'];tool=r['tool'];assert tool==old['tool'] and r['direct']==direct
                assert r['semantic_answer']==feature['semantic_answer']==parse(old['raw']['text'])==old['semantic_answer']
                assert r['teacher_answer_reused'] and r['teacher_source_raw_sha256']==source['raw_sha256']
                view=None
                if tool['status']=='ok':
                    original=tool['view_path'] if mode=='T' else item['image'];view=str(out/'views'/(q+'_'+mode+'.png'))
                    if mode=='T':assert sha256(original)==tool['view_sha256']
                    with Image.open(original) as im,Image.open(view) as actual:assert np.array_equal(np.asarray(canvas(im)),np.asarray(actual))
                expected=final_history(item,'V3',view,tool['status']);assert expected==r['history']
                paths=[part['image'] for message in expected for part in message['content'] if part['type']=='image']
                oldpaths=[part['image'] for message in old['history'] for part in message['content'] if part['type']=='image']
                assert len(paths)==len(oldpaths)==len(r['image_bindings'])
                for path,oldpath,binding in zip(paths,oldpaths,r['image_bindings']):
                    assert binding==dict(path=path,sha256=sha256(path),teacher_path=oldpath,teacher_sha256=sha256(oldpath))
                    with Image.open(path) as a,Image.open(oldpath) as b:assert np.array_equal(np.asarray(a.convert('RGB')),np.asarray(b.convert('RGB')))
                key=json.dumps(expected,sort_keys=True)
                if key not in encoded:encoded[key]=policy.batch(expected,FORCED_PREFIX)['input_ids'][0].tolist()
                assert feature['input_ids']==encoded[key]==old['raw']['input_ids'] and feature['forced_prefix']==FORCED_PREFIX
                assert feature['side_token_ids']==[processor.tokenizer.encode(s,add_special_tokens=False)[0] for s in ('left','right','unknown')]
                assert feature['input_tokens']==len(encoded[key]) and feature['forward_mode']=='no_cache_single_position'
                assert old['raw']['generated_text']==processor.tokenizer.decode(old['raw']['completion_ids'],skip_special_tokens=True)
                assert old['raw']['text']==FORCED_PREFIX+old['raw']['generated_text'] and r['teacher_first_token']==old['raw']['completion_ids'][0]
                agreement=feature['global_argmax_token_id']==r['teacher_first_token'];assert agreement==r['teacher_argmax_agreement']
                if not agreement:stage_mismatch.append(dict(question_id=q,mode=mode))
                computed=public_features(direct,feature,tool['status'],item['question']);feature_error=max(feature_error,float(np.max(np.abs(computed-r['verifier_features']))))
        assert stage_mismatch==status['first_token_argmax_mismatches'];mismatches.extend(dict(r,stage=stage) for r in stage_mismatch)
        forward_seconds[stage]=sum(r['feature']['seconds'] for r in rows);all_by[cohort]=by;teacher_by[cohort]=teacher
        for name in ('config.json','status.json','raw.jsonl'):
            dest=ART/'completed'/stage/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert sha256(dest)==sha256(out/name)
            else:shutil.copyfile(out/name,dest)
            compact[str(dest.relative_to(ART))]=sha256(dest)
    assert feature_error<1e-10
    items=read_jsonl(ART/'fit.jsonl');teacher=teacher_by['fit'];by=all_by['fit'];labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    answers={m:[parse(teacher[r['question_id'],m]['raw']['text']) for r in items] for m in ('D','T','O')}
    hits={m:np.array([a==labels[r['question_id']] for a,r in zip(answers[m],items)],dtype=int) for m in answers}
    x={m:np.array([public_features(by[r['question_id'],m]['direct'],by[r['question_id'],m]['feature'],by[r['question_id'],m]['tool']['status'],r['question']) for r in items]) for m in ('T','O')}
    masks={m:np.array(answers[m])!=np.array(answers['D']) for m in ('T','O')};d=hits['D'];t=hits['T'];y=t-d
    folds=np.array([r['fold'] for r in read_jsonl(anchor.ART/'folds.jsonl')]);assert sha256(anchor.ART/'folds.jsonl')==c['folds_sha256']
    for i in range(0,len(items),2):assert items[i]['source_group']==items[i+1]['source_group'] and folds[i]==folds[i+1]
    oldx=np.array([teacher[r['question_id'],'D']['feature']['features'] for r in items]);init=np.zeros(512,dtype=bool)
    for fold in range(5):
        train=folds!=fold;head=svd_head(oldx,y,np.asarray(train),list(range(32,39)),.2)
        z=np.clip((oldx[~train][:,head['columns']]-head['mean'])/head['std'],-8,8);init[~train]=(z@head['weight']+head['bias'])>0.
    controls=dict(D=tally(np.zeros(512,dtype=bool),d,t,folds,items),T=tally(np.ones(512,dtype=bool),d,t,folds,items),O=tally(np.ones(512,dtype=bool),d,hits['O'],folds,items),Init=tally(init,d,t,folds,items),Confidence=tally(masks['T']&(x['T'][:,0]>0),d,t,folds,items))
    training=json.loads((ART/'training.json').read_text());saved=read_jsonl(ART/'oof.jsonl');candidates=[];score_error=0.
    for columns in c['candidates']['columns']:
        for penalty in c['candidates']['penalties']:
            values=np.zeros(512);counts=[]
            for fold in range(5):
                train=folds!=fold;head=svd_head(x['T'][train],y[train],masks['T'][train],columns,penalty);counts.append(int(masks['T'][train].sum()))
                values[~train]=scores(head,x['T'][~train],np.array(answers['D'])[~train],np.array(answers['T'])[~train])
            record=dict(candidate=len(candidates),columns=columns,penalty=penalty,**tally(masks['T']&(values>0),d,t,folds,items))
            evidence=saved[len(candidates)];score_error=max(score_error,float(np.max(np.abs(values-evidence['scores']))));assert evidence['fold_training_disagreements']==counts;candidates.append(record)
    assert score_error<1e-10 and controls==training['controls'] and candidates==training['candidates']
    eligible=[r for r in candidates if r['correct']>max(controls[a]['correct'] for a in ('D','T','Init')) and r['correct']>=controls['Confidence']['correct']
        and r['pairs']>=max(controls[a]['pairs'] for a in ('D','T','Init','Confidence')) and sum(v>=0 for v in r['fold_gains'])>=4]
    chosen=max(eligible,key=lambda r:(r['pairs'],r['correct'],-r['selected_second'],-len(r['columns']),r['penalty'])) if eligible else None
    assert chosen==training['selected']
    rng=np.random.default_rng(20261111);indices=np.arange(512);patterns=masks['T'].reshape(-1,2)
    for pattern in ((False,False),(False,True),(True,False),(True,True)):
        groups=np.flatnonzero(np.all(patterns==pattern,axis=1));permuted=rng.permutation(groups)
        for dst,src in zip(groups,permuted):indices[2*dst:2*dst+2]=[2*src,2*src+1]
    assert indices.tolist()==training['shuffle_indices'] and np.array_equal(masks['T'],masks['T'][indices])
    head_errors={}
    if chosen:
        for arm,mode,target in [('Verifier','T',y),('Unmarked','O',hits['O']-d),('Shuffle','T',y[indices])]:
            head=svd_head(x[mode],target,masks[mode],chosen['columns'],chosen['penalty']);stored=json.loads((ART/'heads'/(arm+'.json')).read_text())
            error=float(np.max(np.abs(np.r_[head['weight'],head['bias']]-np.r_[stored['weight'],stored['bias']])));assert error<1e-10
            assert sha256(ART/'heads'/(arm+'.json'))==training['heads'][arm]['sha256'];head_errors[arm]=error
    else:assert training['heads']=={}
    result=dict(status='passed',run=str(run),protocol_sha256=sha256(ART/'protocol.json'),script_sha256=sha256(__file__),confidence_forwards_verified=1040,
        reused_teacher_answer_candidates=1560,new_answer_generations=0,unique_input_histories=len(encoded),feature_independent_max_error=feature_error,svd_oof_max_error=score_error,
        head_independent_errors=head_errors,first_token_argmax_mismatches=mismatches,feature_forward_seconds=forward_seconds,controls=controls,candidates=candidates,selected=chosen,
        cv_gain_gate=chosen is not None,fit_disagreements={m:int(v.sum()) for m,v in masks.items()},held_evaluation_complete=False,actual_online_complete=False,
        rl_entry_checks_complete=False,goal_complete=False,evidence_verified=False,seconds=time.perf_counter()-tick)
    write_json(ART/'audit.json',result);write_json(ART/'compact_manifest.json',dict(source_run=str(run),files=compact))
    write_json(ART/'resource_index.json',dict(source_run=str(run),controller=controller,teachers=c['teachers'],answer_adapter=f['answer_adapter'],answer_lora_sha256=f['answer_lora_sha256'],
        git_tracked='protocol/input lists, compact confidence raw/config/status, CV/heads/audit',transfer_required='NAS original teacher runs/images/tool views, frozen model/adapter, new run views/source snapshots and environment',
        regenerable='canvas views from bound tool/original pixels; CPU reports from immutable raw',new_answer_generations=0,held_sources_unrun=36,evidence_verified=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ('candidates',)},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);audit(parser.parse_args().run)
