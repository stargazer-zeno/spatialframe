#!/usr/bin/env python
"""Audit full live routing/tool/answer chronology and developmental utility.

Usage: PYTHONPATH=src python scripts/audit_answer_bandit_online.py --run RUN.
Reconstructs public feature math, original automatic selections/pose/rendering,
pixels/tokens/probabilities, same-question sharing, frozen replay equivalence,
source-group metrics/intervals and completion evidence without new inference.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from mirrorframe.answer_bandit_online import ART,protocol,PILOT_RUN,NAMES
from mirrorframe import answer_bandit as pilot
from mirrorframe import decoupled_router as parent
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.pipeline_v1 import Policy,FORCED_PREFIX
from mirrorframe.single_turn_teacher import decision_history
from mirrorframe.relational_tool_probe import PROMPT
from mirrorframe.query_repair_v3 import adapt
from audit_owner_repair_probe import select


def audit(run):
    import torch
    from transformers import AutoProcessor
    tick=time.perf_counter();torch.set_num_threads(4);p,f,c=protocol();run=Path(run).resolve();out=run/'online';controller=json.loads((run/'controller.json').read_text());cfg=json.loads((out/'config.json').read_text());status=json.loads((out/'status.json').read_text())
    assert controller['status']=='complete' and [v['stage'] for v in controller['stages']]==['online','report'] and all(v['exit_code']==0 for v in controller['stages'])
    assert status['status']=='complete' and cfg['protocol_sha256']==sha256(ART/'protocol.json')
    for name,digest in {**f['sources'],**json.loads((pilot.ART/'protocol.json').read_text())['sources'],**c['sources']}.items():assert cfg['provenance']['source_sha256'][name]==digest
    assert cfg['loaded_lora_sha256']==status['final_lora_sha256']=={a:v['lora_sha256'] for a,v in c['models'].items()}
    for n,key in [('raw.jsonl','raw_sha256'),('routes.jsonl','routes_sha256'),('events.jsonl','events_sha256')]:assert sha256(out/n)==status[key]
    items=read_jsonl(ART/'held.jsonl');assert items==read_jsonl(pilot.ART/'held.jsonl');byitem={r['question_id']:r for r in items};rows=read_jsonl(out/'raw.jsonl');routes=read_jsonl(out/'routes.jsonl');by={(r['question_id'],r['arm'],r['mode']):r for r in rows};route_by={r['question_id']:r for r in routes}
    assert len(rows)==len(by)==936 and len(routes)==len(route_by)==104 and set(by)=={(r['question_id'],a,m) for r in items for a in NAMES for m in ('D','R','RO')}
    assert [r['question_id'] for r in routes]==[r['question_id'] for r in items]
    events=read_jsonl(out/'events.jsonl');assert all(b['monotonic_seconds']>=a['monotonic_seconds'] for a,b in zip(events,events[1:]));event_by=defaultdict(list)
    for event in events:event_by[event['question_id']].append(event)
    assert set(event_by)==set(byitem)
    proc=AutoProcessor.from_pretrained(p['model'],local_files_only=True);proc.image_processor.max_pixels=262144;proc.image_processor.size['longest_edge']=262144;policy=Policy(None,proc);encoded={};head=json.loads((ART/'router.json').read_text());projection=np.load(parent.ART/'projection.npy');feature_math=0.;probability_math=0.;physical={};feature_reproduction=0.;prob_reproduction=0.;answers_same=True;routes_same=True
    previous_routes={r['question_id']:r for r in read_jsonl(pilot.ART/'routes.jsonl')};previous={a:{(r['question_id'],r['mode']):r for r in read_jsonl(PILOT_RUN/('eval_'+a)/'raw.jsonl')} for a in NAMES}
    def tokens(h):
        key=json.dumps(h,sort_keys=True)
        if key not in encoded:encoded[key]=policy.batch(h,FORCED_PREFIX)['input_ids'][0].tolist()
        return encoded[key]
    def check_tool(tool,item):
        path=tool['actual_record'];assert tool['execution_mode']=='actual_on_demand' and tool['cache_hits']==0 and tool['historical_backend_calls']==0 and sha256(path)==tool['actual_sha256']
        actual=json.loads(Path(path).read_text());t=actual['tool'];view=actual['view'];assert actual['question']==item['question'] and actual['image_sha256']==item['image_sha256'];assert t['tool_calls']==len(t['calls'])==tool['current_backend_calls'] and t['elapsed_seconds']==tool['current_backend_seconds'] and t['calls']==tool['backend_component_calls']
        assert t['query_trace']==adapt(item['question']) and t['is_gold'] is False
        with Image.open(item['image']) as source:
            im=source.convert('RGB');w,h=im.size;owner=next((v for v in t['calls'] if v['tool']=='locate_owner'),None);target=next((v for v in t['calls'] if v['tool']=='locate_target'),None)
            if owner and 'candidates' in owner:assert select(owner['candidates'],w,h,t['queries']['direction'])==t.get('selected_owner')
            if target and 'candidates' in target:
                s=t['selected_owner']['box'];dx=(s[2]-s[0])*.1;dy=(s[3]-s[1])*.1;crop=[max(0,math.floor(s[0]-dx)),max(0,math.floor(s[1]-dy)),min(w,math.ceil(s[2]+dx)),min(h,math.ceil(s[3]+dy))];assert crop==target['crop_box'];chosen=select(target['candidates'],crop[2]-crop[0],crop[3]-crop[1],None)
                if chosen:
                    b=chosen['box'];assert t['selected_target']==dict(chosen,box=[b[0]+crop[0],b[1]+crop[1],b[2]+crop[0],b[3]+crop[1]])
                else:assert 'selected_target' not in t
            if 'raw_pose' in t:
                points=t['raw_pose']['points'][0];scores=t['raw_pose']['scores'][0];dense=[]
                for j in range(5,17):
                    pos=points[j];score=scores[j];valid=all(math.isfinite(v) for v in pos+[score]) and score>=.5 and 0<=pos[0]<=w and 0<=pos[1]<=h;dense.append(dict(index=j,position=pos if valid else None,score=score if math.isfinite(score) else None,available=valid))
                assert dense==t['dense_points']
                if t['status']=='ok':
                    indices=(5,6) if t['queries']['anchor_family']=='shoulder' else (11,12);anchors=sorted([points[j] for j in indices],key=tuple);assert anchors==t['observations']['anonymous_anchors'];assert all(scores[j]>=.5 for j in indices)
            if t['status']=='ok':
                g=t['observations'];assert g['subject_box']==t['selected_owner']['box'] and g['target_box']==t['selected_target']['box'];draw=ImageDraw.Draw(im);draw.rectangle(g['subject_box'],outline='#2780e3',width=2);draw.rectangle(g['target_box'],outline='#ffab00',width=3);positions=list(g['anonymous_anchors'])
                for point in t['dense_points']:
                    if point['available'] and point['position'] not in positions:positions.append(point['position'])
                for x,y in positions:draw.ellipse((x-3,y-3,x+3,y+3),fill='#00c898')
            assert sha256(view['image'])==view['image_sha256']
            with Image.open(view['image']) as observed:assert np.array_equal(np.asarray(im),np.asarray(observed))
        assert tool['status']==('ok' if t['status']=='ok' and not view['fallback'] else 'unavailable')
        if tool['status']=='ok':assert tool['view_path']==view['image'] and tool['view_sha256']==view['image_sha256']
        else:assert tool['view_path'] is None
        physical[path]=tool
    for item in items:
        q=item['question_id'];assert sha256(item['image'])==item['image_sha256'];r=route_by[q];feat=r['feature'];assert feat['history']==decision_history(item) and feat['input_ids']==tokens(feat['history']) and feat['forced_prefix']==FORCED_PREFIX
        assert sha256(feat['hidden_path'])==feat['hidden_sha256'];hidden=np.load(feat['hidden_path']).astype(float);hidden/=max(float(np.linalg.norm(hidden)),1e-12);logits=np.array(feat['side_logits']);prob=np.exp(logits-logits.max());prob/=prob.sum();x=np.r_[hidden@projection,prob,np.exp(logits-feat['log_normalizer']).sum(),-(prob*np.log(np.maximum(prob,1e-30))).sum(),float('画面' in item['question']),float('其自身' in item['question'] or '身体' in item['question'])];feature_math=max(feature_math,float(np.max(np.abs(x-feat['features']))));assert feature_math<1e-12
        score=float(np.clip((x[head['columns']]-head['mean'])/head['std'],-8,8)@head['weight']+head['bias']);decision=dict(score=score,probability=float(1/(1+np.exp(-np.clip(score/.1,-60,60)))),call=score>0);assert decision==r['decision'];feature_reproduction=max(feature_reproduction,float(np.max(np.abs(x-previous_routes[q]['feature']['features']))));routes_same&=decision['call']==previous_routes[q]['decision']['call']
        ev=event_by[q];expected=['route_start','decision']+(['tool_request','tool_result'] if decision['call'] else [])+['answer_start','answer_end']*9+['question_end'];assert [v['kind'] for v in ev]==expected and all(ev[1][k]==v for k,v in decision.items())
        tools=[by[q,a,m]['tool'] for a in NAMES for m in ('R','RO')]
        if decision['call']:
            assert all(v==tools[0] for v in tools);tool=tools[0];assert ev[3]['actual_record']==tool['actual_record'] and ev[3]['actual_sha256']==tool['actual_sha256'];assert tool['actual_record'] not in physical;check_tool(tool,item)
        else:assert all(v is None for v in tools)
        for index,(arm,mode) in enumerate((a,m) for a in NAMES for m in ('D','R','RO')):
            row=by[q,arm,mode];selected='D' if mode=='D' or not decision['call'] else 'T' if mode=='R' else 'O';assert row['selected']==selected and row['decision']==decision and row['output_kind']=='categorical_side_action';start=2+(2 if decision['call'] else 0)+2*index;assert ev[start]['arm']==arm and ev[start]['mode']==mode and ev[start]['selected']==selected and ev[start+1]['arm']==arm and ev[start+1]['mode']==mode
            tool=row['tool'];assert (tool is not None)==(selected!='D') and row['deployment_feature_forwards']==int(mode!='D') and row['deployment_tool_requests']==int(selected!='D')
            if selected=='D':expected_history=decision_history(item)
            else:
                content=[dict(type='image',image=item['image'])]
                if tool['status']=='ok':
                    path=out/'views'/(q+'_'+selected+'.png');source=tool['view_path'] if selected=='T' else item['image']
                    with Image.open(source) as im,Image.open(path) as observed:assert np.array_equal(np.asarray(ImageOps.pad(im.convert('RGB'),(512,512),method=Image.Resampling.LANCZOS,color=(32,32,32))),np.asarray(observed))
                    content.append(dict(type='image',image=str(path)))
                content.append(dict(type='text',text=PROMPT+item['question']+'\n附加视图状态：'+tool['status']));expected_history=[dict(role='user',content=content)]
            assert row['history']==expected_history;record=row['record'];assert record['input_ids']==tokens(expected_history) and record['side_token_ids']==[proc.tokenizer.encode(v,add_special_tokens=False)[0] for v in pilot.SIDES];v=np.array(record['side_logits'])/.8;v-=v.max();lp=v-np.log(np.exp(v).sum());probability_math=max(probability_math,float(np.max(np.abs(lp-record['logprobs']))));assert probability_math<3e-6;assert row['semantic_answer']==pilot.SIDES[int(np.argmax(lp))]
            old=previous[arm][q,mode];assert record['input_ids']==old['record']['input_ids'];answers_same&=row['semantic_answer']==old['semantic_answer'];prob_reproduction=max(prob_reproduction,float(np.max(np.abs(np.array(record['logprobs'])-old['record']['logprobs']))))
            seconds=record['seconds']+(feat['seconds'] if mode!='D' else 0.)+(tool['dispatch_seconds'] if selected!='D' else 0.);assert seconds==row['deployment_recorded_seconds']
    assert len(physical)==status['physical_tool_requests']==sum(r['decision']['call'] for r in routes)
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};metrics={};hits={}
    for arm in NAMES:
        for mode in ('D','R','RO'):
            key=arm+'_'+mode;groups=defaultdict(list);values=[]
            for item in items:
                val=by[item['question_id'],arm,mode]['semantic_answer']==labels[item['question_id']];groups[item['source_group']].append(val);values.append(int(val))
            assert all(len(v)==2 for v in groups.values());hits[key]=np.array(values);metrics[key]=dict(correct=sum(values),pairs=sum(all(v) for v in groups.values()),calls=sum(by[r['question_id'],arm,mode]['deployment_tool_requests'] for r in items),recorded_deployment_seconds=sum(by[r['question_id'],arm,mode]['deployment_recorded_seconds'] for r in items))
    saved=json.loads((ART/'results.json').read_text());assert metrics==saved['metrics'];rng=np.random.default_rng(20261114);sample=rng.integers(0,52,size=(2000,52));intervals={}
    for key in ('RL_D','RL_RO','Init_R','SFT_R'):
        a=hits['RL_R'].reshape(-1,2);b=hits[key].reshape(-1,2);q=(a-b).mean(1);paired=a.prod(1)-b.prod(1);intervals[key]=dict(question_gain=int((a-b).sum()),pair_gain=int(paired.sum()),question_delta_ci95=np.quantile(q[sample].mean(1),[.025,.975]).tolist(),pair_delta_ci95=np.quantile(paired[sample].mean(1),[.025,.975]).tolist())
    assert intervals==saved['source_bootstrap'];reproduction=routes_same and answers_same and feature_reproduction<=1e-5 and prob_reproduction<=1e-5;utility=all(metrics['RL_R']['correct']>metrics[k]['correct'] and metrics['RL_R']['pairs']>=metrics[k]['pairs'] for k in ('RL_D','RL_RO'));assert utility==saved['online_agent_utility_gate']
    prior=json.loads((pilot.ART/'audit.json').read_text());assert prior['status']=='passed' and prior['pilot_gain_gate'] is False
    readiness=bool(utility and reproduction and physical and any(t['status']=='ok' for t in physical.values()) and not any(t['cache_hits'] for t in physical.values()));assert readiness==saved['development_rl_readiness']
    compact={};names=['config.json','status.json','raw.jsonl','routes.jsonl','events.jsonl']+[str(Path(path).relative_to(out)) for path in physical]
    for name in names:
        dest=ART/'completed'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert sha256(dest)==sha256(out/name)
        else:shutil.copyfile(out/name,dest)
        compact[str(dest.relative_to(ART))]=sha256(dest)
    result=dict(status='passed',run=str(run),protocol_sha256=sha256(ART/'protocol.json'),script_sha256=sha256(__file__),questions=104,route_forwards=104,answer_forwards=936,unique_histories=len(encoded),events_verified=len(events),physical_tool_requests=len(physical),backend_components=sum(t['current_backend_calls'] for t in physical.values()),available_requests=sum(t['status']=='ok' for t in physical.values()),cache_hits=sum(t['cache_hits'] for t in physical.values()),cold_starts=sum(t['cold_start'] for t in physical.values()),feature_math_error=feature_math,probability_math_error=probability_math,feature_reproduction_error=feature_reproduction,probability_reproduction_error=prob_reproduction,all_decisions_reproduced=bool(routes_same),all_answers_reproduced=bool(answers_same),metrics=metrics,source_bootstrap=intervals,development_rl_readiness=readiness,rl_superiority_proven=False,independent_generalization_proven=False,evidence_verified=False,seconds=time.perf_counter()-tick)
    write_json(ART/'audit.json',result);write_json(ART/'compact_manifest.json',dict(source_run=str(run),files=compact));write_json(ART/'resource_index.json',dict(source_run=str(run),controller=controller,models=c['models'],backend=p['backend'],pilot_audit_sha256=c['pilot_audit_sha256'],git_tracked='protocol/inputs, compact actual routes/tools/answers/events, metrics/audit/index',transfer_required='NAS learned adapters and original Control/base/locator/pose, original images and environment',regenerable='V3 and letterboxed views from actual automatic observations; CPU metrics from compact records',held_sources_unrun=36));print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);audit(parser.parse_args().run)
