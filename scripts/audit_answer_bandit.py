#!/usr/bin/env python
"""Independently audit categorical answer RL/SFT, saved LoRA and held outcomes.

Usage: PYTHONPATH=src python scripts/audit_answer_bandit.py --run RUN.
Rebuilds source split/ridge/router, pixels/tokens, categorical distributions,
samples/rewards/advantages/objectives/budgets and serialized parameter deltas.
Archives compact evidence; does not claim online or independent final success.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image,ImageOps
from mirrorframe.answer_bandit import ART,protocol,SIDES
from mirrorframe import decoupled_router as parent
from mirrorframe import conservative_router as route_module
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.pipeline_v1 import Policy,FORCED_PREFIX
from mirrorframe.single_turn_teacher import decision_history
from mirrorframe.relational_tool_probe import PROMPT


def audit(run):
    import torch
    from transformers import AutoProcessor
    from safetensors import safe_open
    tick=time.perf_counter();torch.set_num_threads(4);p,f,c=protocol();run=Path(run).resolve();controller=json.loads((run/'controller.json').read_text());stages=['smoke','reload_smoke','train_RL','reload_RL','train_SFT','reload_SFT','eval_Init','eval_RL','eval_SFT','report']
    assert controller['status']=='complete' and [s['stage'] for s in controller['stages']]==stages and all(s['exit_code']==0 for s in controller['stages'])
    source_items=read_jsonl(parent.ART/'fit.jsonl');folds=read_jsonl(route_module.ART/'folds.jsonl');train=read_jsonl(ART/'train.jsonl');pool=read_jsonl(ART/'train_pool.jsonl');held=read_jsonl(ART/'held.jsonl');labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};teacher={(r['question_id'],r['mode']):r for r in read_jsonl(route_module.COLLECT/'raw.jsonl')}
    assert pool==[r for r,v in zip(source_items,folds) if v['fold']!=0] and held==[r for r,v in zip(source_items,folds) if v['fold']==0]
    assert not ({r['source_group'] for r in pool}&{r['source_group'] for r in held});sources=list(dict.fromkeys(r['source_group'] for r in pool));order=np.random.default_rng(20261113).permutation(len(sources))[:16];assert train==[r for i in order for r in pool if r['source_group']==sources[i]]
    x=np.array([teacher[r['question_id'],'D']['feature']['features'][32:39] for r in pool]);target=np.array([int(teacher[r['question_id'],'T']['semantic_answer']==labels[r['question_id']])-int(teacher[r['question_id'],'D']['semantic_answer']==labels[r['question_id']]) for r in pool]);mean=x.mean(0);std=np.maximum(x.std(0),1e-6);z=np.clip((x-mean)/std,-8,8);a=np.c_[z,np.ones(len(z))];reg=np.diag([np.sqrt(len(z)*.2)]*7+[0.]);w=np.linalg.lstsq(np.r_[a,reg],np.r_[target,np.zeros(8)],rcond=None)[0];head=json.loads((ART/'router.json').read_text());head_error=float(np.max(np.abs(w-np.r_[head['weight'],head['bias']])));assert head_error<1e-10
    routes={r['question_id']:r for r in read_jsonl(ART/'routes.jsonl')};all_items={r['question_id']:r for r in train+held}
    for q,r in routes.items():
        assert r['feature']==teacher[q,'D']['feature'];score=float(np.clip((np.asarray(r['feature']['features'][32:39])-mean)/std,-8,8)@w[:-1]+w[-1]);assert abs(score-r['decision']['score'])<1e-10 and (score>0)==r['decision']['call']
    proc=AutoProcessor.from_pretrained(p['model'],local_files_only=True);proc.image_processor.max_pixels=262144;proc.image_processor.size['longest_edge']=262144;policy=Policy(None,proc);encoded={};distribution_error=0.;compact={};configs={}
    def archive(stage,names):
        out=run/stage;cfg=json.loads((out/'config.json').read_text());configs[stage]=cfg;assert cfg['protocol_sha256']==sha256(ART/'protocol.json')
        for n,h in {**f['sources'],**c['sources']}.items():assert cfg['provenance']['source_sha256'][n]==h
        assert json.loads((out/'status.json').read_text())['status']=='complete'
        for name in names:
            dest=ART/'completed'/stage/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert sha256(dest)==sha256(out/name)
            else:shutil.copyfile(out/name,dest)
            compact[str(dest.relative_to(ART))]=sha256(dest)
    def check_history(q,h,tool):
        item=all_items[q];assert sha256(item['image'])==item['image_sha256']
        if tool is None:assert h==decision_history(item)
        else:
            old=teacher[q,'T']['tool'];assert tool['status']==old['status'] and tool['execution_sha256']==old['execution_sha256'];content=[dict(type='image',image=item['image'])]
            if tool['status']=='ok':
                path=h[0]['content'][1]['image'];assert sha256(tool['view_path'])==tool['view_sha256'];source=tool['view_path'] if path.endswith('_T.png') else item['image'];assert path.endswith(('_T.png','_O.png'))
                with Image.open(source) as im,Image.open(path) as actual:assert np.array_equal(np.asarray(ImageOps.pad(im.convert('RGB'),(512,512),method=Image.Resampling.LANCZOS,color=(32,32,32))),np.asarray(actual))
                content.append(dict(type='image',image=path))
            content.append(dict(type='text',text=PROMPT+item['question']+'\n附加视图状态：'+tool['status']));assert h==[dict(role='user',content=content)]
    def check_record(h,r):
        nonlocal distribution_error
        key=json.dumps(h,sort_keys=True)
        if key not in encoded:encoded[key]=policy.batch(h,FORCED_PREFIX)['input_ids'][0].tolist()
        assert encoded[key]==r['input_ids'] and r['side_token_ids']==[proc.tokenizer.encode(s,add_special_tokens=False)[0] for s in SIDES]
        logits=np.asarray(r['side_logits'])/.8;v=logits-logits.max();expected=v-np.log(np.exp(v).sum());error=float(np.max(np.abs(expected-r['logprobs'])));distribution_error=max(distribution_error,error);assert error<3e-6 and 0<=r['side_vocab_mass']<=1.00001
    summaries={};math_error=0.;forward_count=0;weight_deltas={}
    for stage,arm,smoke in [('smoke','RL',True),('train_RL','RL',False),('train_SFT','SFT',False)]:
        archive(stage,['config.json','status.json','training.json','records.jsonl','steps.jsonl','reload_probe.jsonl']);out=run/stage;s=json.loads((out/'training.json').read_text());summaries[stage]=s;records=read_jsonl(out/'records.jsonl');steps=read_jsonl(out/'steps.jsonl');items=train[:8] if smoke else train
        assert s['arm']==arm and s['smoke']==smoke and len(records)==4*s['updates'] and len(steps)==s['updates'];assert s['initial_lora_sha256']==s['reference_sha256']==f['answer_lora_sha256'] and s['effective_update'] and s['parameter_l1_change']>0
        assert sha256(out/'records.jsonl')==s['records_sha256'] and sha256(out/'steps.jsonl')==s['steps_sha256'] and sha256(out/'reload_probe.jsonl')==s['probe_sha256']
        generator=torch.Generator(device='cpu').manual_seed(20261113);variance=0;workflow=0.;step_loss=0.;step_variance=0;sampled=0
        for i,r in enumerate(records):
            item=items[i%len(items)];q=item['question_id'];assert r['question_id']==q and r['step']==i//4+1 and r['offset']==i%4 and r['gold']==labels[q];assert (r['tool'] is not None)==routes[q]['decision']['call'];check_history(q,r['history'],r['tool'])
            for name in ('reference','current')+ (('old',) if arm=='RL' else ()):
                check_record(r['history'],r[name]);workflow+=r[name]['seconds'];forward_count+=1
            current=np.array(r['current']['logprobs']);ref=np.array(r['reference']['logprobs']);kl=float((np.exp(ref)*(ref-current)).sum());gold=SIDES.index(labels[q]);assert abs(kl-r['kl'])<2e-6
            if arm=='RL':
                old=np.array(r['old']['logprobs']);actions=torch.multinomial(torch.tensor(old,dtype=torch.float32).exp(),4,replacement=True,generator=generator).tolist();assert actions==r['actions'];rewards=np.array([float(v==gold) for v in actions]);assert rewards.tolist()==r['rewards'];adv=(rewards-rewards.mean())/(rewards.std(ddof=1)+1e-4);assert np.max(np.abs(adv-r['advantages']))<1e-6
                ratio=np.exp(current[actions]-old[actions]);loss=float(-np.minimum(ratio*adv,np.clip(ratio,.8,1.2)*adv).mean()+.02*kl);step_variance+=int(rewards.std(ddof=1)>0);sampled+=4;assert np.max(np.abs(current-old))<=1e-5
                if i<4:assert np.max(np.abs(old-ref))<=1e-6
            else:loss=float(-current[gold]+.02*kl);assert r['actions'] is None and r['old'] is None
            math_error=max(math_error,abs(loss-r['loss']));assert abs(loss-r['loss'])<3e-6;step_loss+=r['loss']/4;workflow+=r['backward_seconds']
            if i%4==3:
                step=steps[i//4];workflow+=step['optimizer_seconds'];assert abs(workflow-step['model_workflow_seconds'])<1e-6 and abs(step_loss-step['loss'])<1e-7 and step_variance==step['variance_groups'] and np.isfinite(step['gradient_norm']);variance+=step_variance;step_loss=0.;step_variance=0
        assert abs(workflow-s['model_workflow_seconds'])<1e-6 and variance==s['variance_groups'] and sampled==s['sampled_actions'];assert sum(v['gradient_norm']>0 for v in steps)==s['positive_gradient_steps']
        if arm=='RL':assert len(steps)==(2 if smoke else 8) and variance>0
        else:
            budget=summaries['train_RL']['model_workflow_seconds'];assert s['budget_seconds']==budget and workflow>=budget and len(steps)<=64 and (len(steps)==1 or steps[-2]['model_workflow_seconds']<budget)
        # Independently hash serialized FP32 LoRA in the recorded parameter order.
        def names(reader):return {k.replace('.lora_A.weight','.lora_A.default.weight').replace('.lora_B.weight','.lora_B.default.weight'):k for k in reader.keys()}
        digest=hashlib.sha256();delta=0.
        with safe_open(out/'adapter/adapter_model.safetensors',framework='np') as new,safe_open(Path(f['answer_adapter']['path'])/'adapter_model.safetensors',framework='np') as initial:
            nn=names(new);oo=names(initial);assert set(nn)==set(oo)==set(configs[stage]['parameter_order'])
            for n in configs[stage]['parameter_order']:
                v=new.get_tensor(nn[n]).astype(np.float32);old=initial.get_tensor(oo[n]).astype(np.float32);digest.update(n.encode());digest.update(v.tobytes());delta+=float(np.abs(v.astype(np.float64)-old.astype(np.float64)).sum())
        assert digest.hexdigest()==s['final_lora_sha256']==s['saved_hash'];assert abs(delta-s['parameter_l1_change'])<max(1e-4,delta*1e-6);weight_deltas[stage]=delta
        reload_stage={'smoke':'reload_smoke','train_RL':'reload_RL','train_SFT':'reload_SFT'}[stage];archive(reload_stage,['config.json','status.json','records.jsonl']);reloaded=read_jsonl(run/reload_stage/'records.jsonl');probe=read_jsonl(out/'reload_probe.jsonl');rs=json.loads((run/reload_stage/'status.json').read_text());assert rs['loaded_lora_sha256']==s['final_lora_sha256'] and rs['max_logprob_error']<=1e-5 and len(probe)==len(reloaded)==4
        for original,loaded in zip(probe,reloaded):
            assert original['question_id']==loaded['question_id'];check_record(original['history'],original['record']);check_record(original['history'],loaded['record']);assert np.max(np.abs(np.array(original['record']['logprobs'])-loaded['record']['logprobs']))<=1e-5;forward_count+=2
    scores={};eval_count=0
    for arm in ('Init','RL','SFT'):
        stage='eval_'+arm;archive(stage,['config.json','status.json','raw.jsonl']);out=run/stage;rows=read_jsonl(out/'raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows};assert len(by)==len(rows)==312 and set(by)=={(r['question_id'],m) for r in held for m in ('D','R','RO')};expected=f['answer_lora_sha256'] if arm=='Init' else summaries['train_'+arm]['final_lora_sha256'];assert configs[stage]['loaded_lora_sha256']==expected
        for r in rows:
            q=r['question_id'];decision=routes[q]['decision'];selected='D' if r['mode']=='D' or not decision['call'] else 'T' if r['mode']=='R' else 'O';assert r['selected']==selected and r['route']==decision and r['output_kind']=='categorical_side_action';check_history(q,r['history'],r['tool']);check_record(r['history'],r['record']);assert r['semantic_answer']==SIDES[int(np.argmax(r['record']['logprobs']))];eval_count+=1;forward_count+=1
        for mode in ('D','R','RO'):
            groups=defaultdict(list);hits=[]
            for item in held:
                hit=by[item['question_id'],mode]['semantic_answer']==labels[item['question_id']];groups[item['source_group']].append(hit);hits.append(hit)
            assert all(len(v)==2 for v in groups.values());scores[arm+'_'+mode]=dict(correct=sum(hits),pairs=sum(all(v) for v in groups.values()),calls=sum(by[r['question_id'],mode]['selected']!='D' for r in held))
    saved=json.loads((ART/'results.json').read_text());gate=all(scores['RL_R']['correct']>scores[k]['correct'] and scores['RL_R']['pairs']>=scores[k]['pairs'] for k in ('RL_D','RL_RO','Init_R','SFT_R'));assert scores==saved['results'] and gate==saved['pilot_gain_gate']
    result=dict(status='passed',run=str(run),protocol_sha256=sha256(ART/'protocol.json'),script_sha256=sha256(__file__),ridge_svd_error=head_error,distribution_max_error=distribution_error,objective_max_error=math_error,unique_histories=len(encoded),verified_model_forwards=forward_count,held_forwards=eval_count,independent_parameter_l1_changes=weight_deltas,results=scores,pilot_gain_gate=gate,actual_online_complete=False,goal_complete=False,evidence_verified=False,seconds=time.perf_counter()-tick)
    write_json(ART/'audit.json',result);write_json(ART/'compact_manifest.json',dict(source_run=str(run),files=compact));write_json(ART/'resource_index.json',dict(source_run=str(run),controller=controller,initial_adapter=f['answer_adapter'],learned_adapters={k:v['adapter'] for k,v in summaries.items()},git_tracked='protocol/split/router/public states, compact training probabilities/rewards/steps/reload/evaluation and audit',transfer_required='NAS learned adapters with hashes, base model, original Control, original teacher/raw/geometry, images and environment',regenerable='canvas views and CPU reports from immutable raw',held_sources_unrun=36));print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);audit(parser.parse_args().run)
