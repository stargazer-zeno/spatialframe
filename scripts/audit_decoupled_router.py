#!/usr/bin/env python
"""Independently audit public features, utility fitting and real routed answers.

Usage: PYTHONPATH=src python scripts/audit_decoupled_router.py --run RUN.
Rebuilds tokens/pixels/features, independently replays NumPy Adam and scoring;
archives compact evidence without mutating or repeating model inference.
"""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.decoupled_router import ART,protocol
from mirrorframe.single_turn_teacher import decision_history
from mirrorframe.relational_tool_probe import history as final_history
from mirrorframe.relational_grounding import canvas
from mirrorframe.pipeline_v1 import Policy,FORCED_PREFIX


def parse(text):
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError('duplicate')
            d[k]=v
        return d
    try:r=json.loads(text,object_pairs_hook=unique)
    except (ValueError,TypeError):return None
    if isinstance(r,dict) and set(r)=={'action','semantic_answer'} and r['action']=='answer' and r['semantic_answer'] in ('left','right','unknown'):return r['semantic_answer']
    return None


def score(h,vector):
    z=np.clip((np.asarray(vector)-np.asarray(h['mean']))/np.asarray(h['std']),-8,8)
    value=float(z@np.asarray(h['weight'])+h['bias'])
    return dict(score=value,probability=float(1/(1+np.exp(-np.clip(value/.1,-60,60)))),call=value>0)


def numpy_adam(z,y):
    """Independent analytic gradients and Adam implementation, not trainer calls."""
    w=np.zeros(z.shape[1]+1);m=np.zeros_like(w);v=np.zeros_like(w)
    for step in range(1,401):
        err=z@w[:-1]+w[-1]-y
        grad=np.r_[2*z.T@err/len(y)+.04*w[:-1],2*err.mean()]
        m=.9*m+.1*grad;v=.999*v+.001*grad*grad
        w-=.01*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    return w


def audit(run):
    import torch
    from transformers import AutoProcessor
    tick=time.perf_counter();run=Path(run).resolve();p,f=protocol();controller=json.loads((run/'controller.json').read_text())
    assert controller['status']=='complete' and len(controller['stages'])==5 and all(s['exit_code']==0 for s in controller['stages'])
    torch.set_num_threads(4);processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144
    policy=Policy(None,processor);encoded={};features={};compact={};all_rows={};count=0
    projection=np.load(ART/'projection.npy');labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    heads={arm:json.loads((ART/'heads'/f'{arm}.json').read_text()) for arm in ('Router','Shuffle')}
    def archive(stage,names):
        dest=ART/'completed'/stage;dest.mkdir(parents=True,exist_ok=True)
        for name in names:
            source=run/stage/name;target=dest/name;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha256(target)==sha256(source)
            else:shutil.copyfile(source,target)
            compact[str(target.relative_to(ART))]=sha256(target)
    for stage in ('smoke','collect','evaluate','live'):
        out=run/stage;c=json.loads((out/'config.json').read_text());s=json.loads((out/'status.json').read_text())
        assert s['status']=='complete' and s['raw_sha256']==sha256(out/'raw.jsonl')
        assert c['protocol_sha256']==sha256(ART/'protocol.json') and c['loaded_lora_sha256']==s['final_lora_sha256']==f['answer_lora_sha256']
        for name,digest in f['sources'].items():assert c['provenance']['source_sha256'][name]==digest
        if stage in ('evaluate','live'):
            for arm in heads:assert c['head_sha256'][arm]==sha256(ART/'heads'/f'{arm}.json')
        names=('fit','validation') if stage=='collect' else (('calibration',) if stage=='evaluate' else (stage,))
        items={i['question_id']:i for name in names for i in read_jsonl(ART/(name+'.jsonl'))}
        modes=('D','T','O') if stage in ('smoke','collect') else ('D','ROUTER') if stage=='live' else ('D','T','O','ROUTER','SHUFFLE','ROUTER_O')
        rows=read_jsonl(out/'raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows}
        assert len(rows)==len(by)==len(items)*len(modes) and set(by)=={(q,m) for q in items for m in modes}
        for q,item in items.items():
            assert sha256(item['image'])==item['image_sha256']
            feature=by[q,'D']['feature'];assert feature['history']==decision_history(item)
            assert feature['forced_prefix']==FORCED_PREFIX and feature['input_ids']==by[q,'D']['raw']['input_ids']
            assert sha256(feature['hidden_path'])==feature['hidden_sha256']
            h=np.load(feature['hidden_path']).astype(np.float64);h/=max(float(np.linalg.norm(h)),1e-12)
            logits=np.asarray(feature['side_logits']);prob=np.exp(logits-logits.max());prob/=prob.sum()
            vector=np.r_[h@projection,prob,np.exp(logits-feature['log_normalizer']).sum(),-(prob*np.log(np.maximum(prob,1e-30))).sum(),float('画面' in item['question']),float('其自身' in item['question'] or '身体' in item['question'])]
            assert np.max(np.abs(vector-feature['features']))<1e-12
            assert feature['side_token_ids']==[processor.tokenizer.encode(t,add_special_tokens=False)[0] for t in ('left','right','unknown')]
            features[stage,q]=vector
            for mode in modes:
                r=by[q,mode];assert r['feature']==feature
                predicted={arm:score(heads[arm],vector) for arm in heads} if stage in ('evaluate','live') else {}
                assert r['scores']==predicted
                selected=mode
                if mode in ('ROUTER','SHUFFLE','ROUTER_O'):
                    a='Shuffle' if mode=='SHUFFLE' else 'Router';selected=('O' if mode=='ROUTER_O' else 'T') if predicted[a]['call'] else 'D'
                assert r['selected']==selected and bool(r['tool'])==(selected!='D')
                if selected=='D':expected=decision_history(item)
                else:
                    tool=r['tool'];view=None
                    if tool['status']=='ok':
                        source=tool['view_path'] if selected=='T' else item['image'];view=str(out/'views'/(q+'_'+selected+'.png'))
                        if selected=='T':assert sha256(source)==tool['view_sha256']
                        with Image.open(source) as im,Image.open(view) as actual:assert np.array_equal(np.asarray(canvas(im)),np.asarray(actual))
                    expected=final_history(item,'V3',view,tool['status'])
                    if stage=='live':
                        assert tool['execution_mode']=='actual_on_demand' and tool['cache_hits']==0
                        assert sha256(tool['actual_record'])==tool['actual_sha256']
                        actual=json.loads(Path(tool['actual_record']).read_text())
                        assert actual['question']==item['question'] and actual['image_sha256']==item['image_sha256']
                        assert actual['tool']['tool_calls']==tool['current_backend_calls']
                assert expected==r['history'];raw=r['raw'];assert raw['forced_prefix']==FORCED_PREFIX
                key=json.dumps(expected,sort_keys=True)
                if key not in encoded:encoded[key]=policy.batch(expected,FORCED_PREFIX)['input_ids'][0].tolist()
                assert raw['input_ids']==encoded[key]
                assert raw['generated_text']==processor.tokenizer.decode(raw['completion_ids'],skip_special_tokens=True)
                assert raw['text']==FORCED_PREFIX+raw['generated_text'] and raw['generated_tokens']==len(raw['completion_ids'])
                assert raw['input_tokens']==len(encoded[key]) and raw['generated_tokens']<=256
                assert parse(raw['text'])==r['semantic_answer']
                # Canonical repeated branches must genuinely reproduce the baseline.
                if selected=='D':assert raw['text']==by[q,'D']['raw']['text']
                if stage=='evaluate' and selected in ('T','O'):assert raw['text']==by[q,selected]['raw']['text']
                count+=1
        all_rows[stage]=by;archive(stage,['config.json','status.json','raw.jsonl'])
        if stage=='live':archive(stage,[str(path.relative_to(out)) for path in sorted(out.glob('actual_tool_*/raw.json'))])
    fit_items=read_jsonl(ART/'fit.jsonl');x=np.asarray([features['collect',r['question_id']] for r in fit_items])
    mean=x.mean(0);std=np.maximum(x.std(0),1e-6);z=np.clip((x-mean)/std,-8,8)
    by=all_rows['collect'];y=np.array([int(by[r['question_id'],'T']['semantic_answer']==labels[r['question_id']])-int(by[r['question_id'],'D']['semantic_answer']==labels[r['question_id']]) for r in fit_items],dtype=float)
    permutation=np.random.default_rng(20261106).permutation(256);indices=np.array([j for k in permutation for j in (2*k,2*k+1)])
    train=json.loads((ART/'heads/training.json').read_text());assert train['shuffle_indices']==indices.tolist()
    optimizer_errors={}
    for arm,target in [('Router',y),('Shuffle',y[indices])]:
        head=heads[arm];assert np.array_equal(mean,head['mean']) and np.array_equal(std,head['std'])
        computed=numpy_adam(z,target);saved=np.r_[head['weight'],head['bias']]
        error=float(np.abs(computed-saved).max());assert error<1e-8
        assert train['summaries'][arm]['head_sha256']==sha256(ART/'heads'/f'{arm}.json')
        assert train['summaries'][arm]['steps']==400 and train['summaries'][arm]['parameter_l1_change']>0
        optimizer_errors[arm]=error
    metrics={}
    for cohort,stage in [('fit','collect'),('validation','collect'),('calibration','evaluate'),('live','live')]:
        items=read_jsonl(ART/(cohort+'.jsonl'));by=all_rows[stage];results={}
        modes=('D','T','O','ROUTER','SHUFFLE','ROUTER_O') if stage!='live' else ('D','ROUTER')
        for mode in modes:
            correct=0;pairs=defaultdict(list);calls=available=errors=0;cost=Counter();predictions={}
            for item in items:
                q=item['question_id'];selected=mode
                if stage=='collect' and mode in ('ROUTER','SHUFFLE','ROUTER_O'):
                    a='Shuffle' if mode=='SHUFFLE' else 'Router';selected=('O' if mode=='ROUTER_O' else 'T') if score(heads[a],features[stage,q])['call'] else 'D'
                    record=by[q,selected]
                else:record=by[q,mode];selected=record['selected']
                pred=record['semantic_answer'];hit=pred==labels[q];correct+=hit;pairs[item['pair_id']].append(hit);predictions[q]=pred
                calls+=int(selected!='D');available+=int(record['tool'] is not None and record['tool']['status']=='ok')
                errors+=int(parse(record['raw']['text']) is None)
                for name in ('input_tokens','generated_tokens','visual_tokens','generation_seconds','image_encodings'):cost[name]+=record['raw'][name]
            results[mode]=dict(correct=correct,questions=len(items),pairs=sum(all(v) for v in pairs.values()),pair_denominator=len(pairs),calls=calls,available_calls=available,format_errors=errors,
                counterfactual_composition=stage=='collect' and mode in ('ROUTER','SHUFFLE','ROUTER_O'),cost=dict(cost))
        metrics[cohort]=results
    cal=metrics['calibration'];r=cal['ROUTER'];online=all_rows['live'];live_success=sum(x['mode']=='ROUTER' and x['tool'] is not None and x['tool']['status']=='ok' and x['tool']['current_backend_calls']>0 for x in online.values())
    disagreement=[]
    for item in read_jsonl(ART/'live.jsonl'):
        q=item['question_id']
        if online[q,'ROUTER']['semantic_answer']!=all_rows['evaluate'][q,'ROUTER']['semantic_answer']:disagreement.append(q)
    gate=r['correct']>max(cal['D']['correct'],cal['SHUFFLE']['correct'],cal['ROUTER_O']['correct']) and r['pairs']>=max(cal['D']['pairs'],cal['SHUFFLE']['pairs']) and 1<=r['calls']<=95 and live_success>0 and not disagreement
    # Report source-paired uncertainty; no selection or test-set threshold tuning.
    items=read_jsonl(ART/'calibration.jsonl');groups=defaultdict(list)
    for item in items:groups[item['pair_id']].append(item['question_id'])
    rng=np.random.default_rng(20261106);indices=rng.integers(0,len(groups),size=(2000,len(groups)))
    intervals={}
    for mode in ('D','T','SHUFFLE','ROUTER_O'):
        differences=[]
        for qs in groups.values():
            lhs=all(all_rows['evaluate'][q,'ROUTER']['semantic_answer']==labels[q] for q in qs)
            rhs=all(all_rows['evaluate'][q,mode]['semantic_answer']==labels[q] for q in qs)
            differences.append(int(lhs)-int(rhs))
        a=np.array(differences);intervals[mode]=dict(pair_difference_pp=float(a.mean()*100),ci95_pp=np.quantile(a[indices].mean(1)*100,[.025,.975]).tolist())
    feature_cost={stage:sum(all_rows[stage][q,'D']['feature']['seconds'] for s,q in features if s==stage) for stage in all_rows}
    result=dict(status='passed',run=str(run),protocol_sha256=sha256(ART/'protocol.json'),script_sha256=sha256(__file__),records_verified=count,feature_records_verified=len(features),unique_answer_histories=len(encoded),
        optimizer_independent_max_errors=optimizer_errors,fit_targets=dict(positive=int((y>0).sum()),negative=int((y<0).sum()),tie=int((y==0).sum())),metrics=metrics,pair_intervals=intervals,
        feature_forward_seconds=feature_cost,live_successful_autonomous_calls=live_success,live_replay_answer_disagreements=disagreement,development_gain_gate=gate,
        rl_entry_checks_complete=False,goal_complete=False,CPU_seconds=time.perf_counter()-tick,compact_sha256=compact,evidence_verified=False)
    write_json(ART/'audit.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('compact_sha256','metrics')},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);audit(parser.parse_args().run)
