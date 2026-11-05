#!/usr/bin/env python
"""Independently reproduce hidden residual CV using singular-value ridge factors.

Usage: OPENBLAS_NUM_THREADS=4 PYTHONPATH=src python scripts/audit_hidden_router.py
--run RUN. Checks original vector hashes/projection/source folds, uses augmented
least squares for anchor and SVD for residuals, and records explicit skipped GPU
stages. No inference, labels outside fit, or model-weight loading is performed.
"""
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
from mirrorframe.hidden_router import ART,protocol,COLUMNS
from mirrorframe import conservative_router as base
from mirrorframe import decoupled_router as parent
from mirrorframe import paired_policy as prior
from mirrorframe.io import read_jsonl,write_json,sha256


def anchor_fit(x,y):
    values=x[:,COLUMNS];mean=values.mean(0);std=np.maximum(values.std(0),1e-6);z=np.clip((values-mean)/std,-8,8)
    a=np.c_[z,np.ones(len(z))];reg=np.diag([np.sqrt(len(z)*.2)]*len(COLUMNS)+[0.])
    w=np.linalg.lstsq(np.r_[a,reg],np.r_[y,np.zeros(len(COLUMNS)+1)],rcond=None)[0]
    return dict(mean=mean,std=std,weight=w[:-1],bias=w[-1])


def anchor_scores(head,x):
    return np.clip((x[:,COLUMNS]-head['mean'])/head['std'],-8,8)@head['weight']+head['bias']


def svd_residual(values,targets,penalties):
    mean=values.mean(0);scale=max(float(np.sqrt(np.mean(np.sum((values-mean)**2,axis=1)))),1e-12)
    z=(values-mean)/scale;center=float(targets.mean());u,s,vt=np.linalg.svd(z,full_matrices=False);projected=u.T@(targets-center)
    models={}
    for penalty in penalties:
        weight=vt.T@(s/(s*s+len(z)*penalty)*projected)
        models[penalty]=dict(mean=mean,scale=scale,weight=weight,bias=center,effective_df=float(np.sum(s*s/(s*s+len(z)*penalty))))
    return models


def tally(scores,threshold,d,t,folds):
    calls=scores>threshold;correct=np.where(calls,t,d)
    return dict(correct=int(correct.sum()),pairs=int(correct.reshape(-1,2).prod(1).sum()),calls=int(calls.sum()),fold_gains=[int((correct-d)[folds==k].sum()) for k in range(5)])


def audit(run):
    tick=time.perf_counter();p,f,c=protocol();run=Path(run).resolve();training=json.loads((ART/'training.json').read_text());controller=json.loads((run/'controller.json').read_text())
    assert not training['cv_added_information'] and training['selected'] is None
    assert controller['status']=='complete' and controller['stages']==[] and controller['evaluation_status']=='not_run_no_cv_advantage'
    assert all(not (run/stage).exists() for stage in ('smoke','reload','evaluate','live'))
    original_status=json.loads((base.COLLECT/'status.json').read_text())
    assert original_status['status']=='complete' and sha256(base.COLLECT/'raw.jsonl')==c['fit_raw_sha256']==original_status['raw_sha256']==prior.protocol()[2]['fit_raw_sha256']
    assert sha256(base.ART/'folds.jsonl')==c['folds_sha256']
    items=read_jsonl(parent.ART/'fit.jsonl');raw={(r['question_id'],r['mode']):r for r in read_jsonl(base.COLLECT/'raw.jsonl')}
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};manifest=read_jsonl(ART/'hidden_manifest.jsonl')
    assert len(manifest)==len(items)==512
    x=np.array([raw[r['question_id'],'D']['feature']['features'] for r in items]);hidden=[]
    for item,entry in zip(items,manifest):
        feature=raw[item['question_id'],'D']['feature'];assert entry['question_id']==item['question_id'] and entry['source_group']==item['source_group']
        assert entry['path']==feature['hidden_path'] and entry['sha256']==feature['hidden_sha256']==sha256(entry['path'])
        vector=np.load(entry['path']).astype(np.float64);assert vector.shape==(2560,) and np.isfinite(vector).all()
        hidden.append(vector/ max(float(np.sqrt(np.sum(vector**2))),1e-12))
    hidden=np.array(hidden);projection=np.load(parent.ART/'projection.npy');projected=hidden@projection
    projection_error=float(np.max(np.abs(projected-x[:,:32])));assert projection_error<1e-12
    d=np.array([raw[r['question_id'],'D']['semantic_answer']==labels[r['question_id']] for r in items],dtype=int)
    t=np.array([raw[r['question_id'],'T']['semantic_answer']==labels[r['question_id']] for r in items],dtype=int);y=t-d
    fold_rows=read_jsonl(base.ART/'folds.jsonl');folds=np.array([r['fold'] for r in fold_rows]);expected=np.empty(256,dtype=int)
    for rank,pair in enumerate(np.random.default_rng(20261107).permutation(256)):expected[pair]=rank%5
    assert np.array_equal(folds,np.repeat(expected,2))
    for i,item in enumerate(items):
        assert fold_rows[i]['question_id']==item['question_id'] and fold_rows[i]['source_group']==item['source_group']
        assert items[2*(i//2)]['source_group']==item['source_group']
    held=read_jsonl(ART/'held.jsonl');old=read_jsonl(parent.TEACHER/'selection.jsonl')+sum([read_jsonl(parent.ART/(n+'.jsonl')) for n in ('fit','validation','smoke')],[])+read_jsonl(base.ART/'held.jsonl')
    assert len(held)==72 and len({r['source_group'] for r in held})==36
    for key in ('source_group','image_sha256','pair_id'):assert not {r[key] for r in held}&{r[key] for r in old}
    values={'full':hidden,'projection':projected};oof={(rep,penalty):np.zeros(512) for rep in c['representations'] for penalty in c['penalties']};anchor_oof=np.zeros(512);complexity=[]
    for fold in range(5):
        mask=folds!=fold;anchor=anchor_fit(x[mask],y[mask]);anchor_oof[~mask]=anchor_scores(anchor,x[~mask]);targets=y[mask]-anchor_scores(anchor,x[mask])
        for rep in c['representations']:
            models=svd_residual(values[rep][mask],targets,c['penalties'])
            for penalty,model in models.items():
                oof[rep,penalty][~mask]=anchor_oof[~mask]+((values[rep][~mask]-model['mean'])/model['scale'])@model['weight']+model['bias']
                complexity.append(dict(fold=fold,representation=rep,penalty=penalty,effective_df=model['effective_df']))
    saved={(r['representation'],r['penalty']):np.array(r['scores']) for r in read_jsonl(ART/'oof.jsonl')}
    errors={str(key):float(np.max(np.abs(oof[key]-saved[key]))) for key in oof};anchor_error=float(np.max(np.abs(anchor_oof-json.loads((ART/'anchor_oof.json').read_text()))))
    assert max(errors.values())<1e-10 and anchor_error<1e-10
    candidates=[]
    for rep in c['representations']:
        for penalty in c['penalties']:
            for threshold in c['thresholds']:candidates.append(dict(representation=rep,penalty=penalty,threshold=threshold,**tally(oof[rep,penalty],threshold,d,t,folds)))
    anchor_result=tally(anchor_oof,0.,d,t,folds);assert candidates==training['candidates'] and anchor_result==training['anchor']
    eligible=[r for r in candidates if r['correct']>=anchor_result['correct'] and r['pairs']>=anchor_result['pairs']
        and (r['correct']>anchor_result['correct'] or r['pairs']>anchor_result['pairs'] or r['calls']<anchor_result['calls']) and sum(v>=0 for v in r['fold_gains'])>=4]
    assert eligible==[]
    all_anchor=anchor_fit(x,y);head=json.loads((ART/'heads/Init.json').read_text())
    for field in ('mean','std','weight','bias'):assert np.max(np.abs(np.asarray(head['base'][field])-all_anchor[field]))<1e-12
    for arm in ('Init','Router','Matched','Shuffle'):
        h=json.loads((ART/'heads'/(arm+'.json')).read_text());assert h['base']==head['base'] and h['representation']=='none' and h['threshold']==0.
        assert sha256(ART/'heads'/(arm+'.json'))==training['head_sha256'][arm]
    assert training['shuffle_indices']==np.array([[2*i,2*i+1] for i in np.random.default_rng(20261110).permutation(256)]).ravel().tolist()
    write_json(ART/'effective_complexity.json',complexity)
    dest=ART/'completed/controller.json';dest.parent.mkdir(exist_ok=True)
    if dest.exists():assert sha256(dest)==sha256(run/'controller.json')
    else:shutil.copyfile(run/'controller.json',dest)
    result=dict(status='passed',run=str(run),source_commit_at_audit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),protocol_sha256=sha256(ART/'protocol.json'),script_sha256=sha256(__file__),
        hidden_records_verified=512,source_pairs=256,candidates_verified=len(candidates),svd_oof_max_error=max(errors.values()),anchor_max_error=anchor_error,projection_max_error=projection_error,
        anchor=anchor_result,selected=None,cv_added_information=False,actual_new_answer_generations=0,actual_new_feature_forwards=0,
        evaluation_status=controller['evaluation_status'],new_sampling_update_run=False,development_gain_gate=False,goal_complete=False,evidence_verified=False,seconds=time.perf_counter()-tick)
    write_json(ART/'audit.json',result);write_json(ART/'compact_manifest.json',dict(source_run=str(run),files={'completed/controller.json':sha256(dest)}))
    write_json(ART/'resource_index.json',dict(source_run=str(run),controller=controller,original_feature_run=str(base.COLLECT),original_feature_raw_sha256=c['fit_raw_sha256'],
        git_tracked='protocol, hidden path/SHA manifest, OOF, small heads, training/CV/audit, terminal controller',
        transfer_required='original NAS hidden vectors for reproduction; frozen model and images only for a later real inference stage',
        new_model_inference=False,reserved_sources_unrun=36,evidence_verified=False))
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);audit(parser.parse_args().run)
