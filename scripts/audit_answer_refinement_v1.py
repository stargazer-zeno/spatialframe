#!/usr/bin/env python
"""Independent audit of paired warm-start RL/extra-SFT and adaptive endpoint.

Usage: PYTHONPATH=src python scripts/audit_answer_refinement_v1.py --run RUN.
Rebuilds actual processor inputs and categorical probabilities from raw logits,
checks saved FP32 tensors, reloads, split/selection, live chronology and scores.
Writes audit evidence only; no model inference, optimizer, or tool execution.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
from PIL import Image
from mirrorframe.answer_refinement_v1 import ART,ROOT,SEEDS,protocol
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.pipeline_resources import Replay
from mirrorframe.pipeline_v1 import Policy,FORCED_PREFIX
from mirrorframe.single_turn_teacher import decision_history
from mirrorframe.relational_tool_probe import history as final_history
from mirrorframe.relational_grounding import canvas
from mirrorframe import decoupled_router as parent
from mirrorframe import conservative_router as router


def expected_checkpoint_hash(checkpoint, config):
    """Use the pinned Init identity; all new adapters require their epoch hash."""
    if checkpoint == config['initial_adapter']:
        return config['initial_lora_sha256']
    metadata=Path(checkpoint['path']).parent/'training.json'
    return json.loads(metadata.read_text())['final_lora_sha256']


def audit(run):
    import torch
    from transformers import AutoProcessor
    from safetensors import safe_open
    tick=time.perf_counter();torch.set_num_threads(4);p,f,c=protocol();run=Path(run);state=json.loads((run/'controller.json').read_text())
    assert not state['active'] and state['status']!='running'
    assert abs(sum(x['seconds'] for x in state['completed'])-state['gpu_wall_seconds'])<1e-6
    assert state['gpu_wall_seconds']<=86400
    inherited=[{k:v for k,v in x.items() if k not in ('inherited','parent_run')} for x in state['completed'] if x.get('inherited')]
    assert inherited==json.loads((Path(c['parent_run'])/'controller.json').read_text())['completed']
    processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True);processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144;policy=Policy(None,processor)
    items={r['question_id']:r for name in ('train','dev','endpoint') for r in read_jsonl(ART/(name+'.jsonl'))};labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    token_cache={};image_sha={};distribution_error=loss_error=0.;forward_count=0;weights={};completed_train=[]
    def tokens(h):
        canonical=json.loads(json.dumps(h))
        for turn in canonical:
            for part in turn['content']:
                if part['type']=='image':
                    path=part['image']
                    if path not in image_sha:image_sha[path]=sha256(path)
                    part['image']=image_sha[path]
        key=json.dumps(canonical,sort_keys=True)
        if key not in token_cache:token_cache[key]=policy.batch(h,FORCED_PREFIX)['input_ids'][0].tolist()
        return token_cache[key]
    def record(h,r):
        nonlocal distribution_error,forward_count
        assert r['input_ids']==tokens(h)
        ids=[processor.tokenizer.encode(s,add_special_tokens=False) for s in ('left','right','unknown')]
        assert all(len(v)==1 for v in ids) and [v[0] for v in ids]==r['side_token_ids']
        logits=np.asarray(r['side_logits'],float)/.8;logp=logits-np.logaddexp.reduce(logits);err=float(np.max(np.abs(logp-r['logprobs'])));distribution_error=max(distribution_error,err);assert err<3e-6
        assert r['visual_tokens']==r['input_ids'].count(248056);forward_count+=1
        return np.asarray(r['logprobs'],float)
    def history(q,h,tool,selected):
        item=items[q]
        if selected=='D':assert h==decision_history(item) and tool is None;return
        view=None
        if tool['status']=='ok':
            view=h[0]['content'][1]['image'];source=tool['view_path'] if selected=='T' else item['image']
            if selected=='T':assert sha256(source)==tool['view_sha256']
            with Image.open(source) as im,Image.open(view) as observed:assert np.array_equal(np.asarray(canvas(im)),np.asarray(observed))
        assert h==final_history(item,'V3',view,tool['status'])
    def tensor_audit(ep,order):
        summary=json.loads((ep/'training.json').read_text());warm=c['warm_starts'][str(summary['seed'])];digest=hashlib.sha256();initial_hash=hashlib.sha256();delta=0.
        def mapping(reader):return {k.replace('.lora_A.weight','.lora_A.default.weight').replace('.lora_B.weight','.lora_B.default.weight'):k for k in reader.keys()}
        with safe_open(ep/'adapter/adapter_model.safetensors',framework='np') as new,safe_open(Path(warm['adapter']['path'])/'adapter_model.safetensors',framework='np') as original:
            nn,oo=mapping(new),mapping(original);assert set(nn)==set(oo)==set(order)
            for name in order:
                v=new.get_tensor(nn[name]).astype(np.float32);old=original.get_tensor(oo[name]).astype(np.float32)
                digest.update(name.encode());digest.update(v.tobytes());initial_hash.update(name.encode());initial_hash.update(old.tobytes());delta+=float(np.abs(v.astype(float)-old.astype(float)).sum())
        assert initial_hash.hexdigest()==summary['initial_lora_sha256']==warm['lora_sha256']
        assert digest.hexdigest()==summary['final_lora_sha256'];assert abs(delta-summary['parameter_l1_change'])<max(1e-4,delta*1e-6);weights[str(ep)]=delta
    routes={r['question_id']:r for r in read_jsonl(ART/'routes.jsonl')};provider=Replay(p)
    all_eval={}
    for stage in state['completed']:
        if stage.get('inherited') or stage['status']!='complete':continue
        root=run/stage['stage'];cfg=json.loads((root/'config.json').read_text());status=json.loads((root/'status.json').read_text())
        assert cfg['protocol_sha256']==sha256(ART/'protocol.json')
        for name,digest in cfg['provenance']['source_sha256'].items():assert sha256(root/'source_snapshot'/name)==digest
        if cfg['action']=='train':
            assert sha256(root/'records.jsonl')==status['records_sha256'] and sha256(root/'steps.jsonl')==status['steps_sha256'] and sha256(root/'contexts.jsonl')==status['contexts_sha256']
            contexts={r['question_id']:r for r in read_jsonl(root/'contexts.jsonl')};rr=read_jsonl(root/'records.jsonl');steps=read_jsonl(root/'steps.jsonl');rng=torch.Generator(device='cpu').manual_seed(cfg['seed'])
            train=read_jsonl(ART/'train.jsonl');order=[]
            if cfg['smoke']:
                order=[r['question_id'] for r in read_jsonl(ROOT/'artifacts/answer_bandit_v1/train.jsonl')[:8]]
            else:
                for epoch in range(1,cfg['epochs']+1):
                    ids=sorted(r['question_id'] for r in train);random.Random(cfg['seed']+epoch*1000003).shuffle(ids);order+=ids
            assert [r['question_id'] for r in rr]==order and len(steps)==len(order)//4
            for q,v in contexts.items():
                selected='T' if routes[q]['decision']['call'] else 'D';history(q,v['history'],v['tool'],selected)
                if v['tool']:
                    expected=provider(items[q]['image'],items[q]['question'])
                    assert all(v['tool'].get(k)==val for k,val in expected.items() if k!='dispatch_seconds')
            workflow=0.;step_loss=0.;variance=0;step_variance=0;sampled=0
            for i,r in enumerate(rr):
                assert r['step']==i//4+1 and r['offset']==i%4 and r['gold']==labels[r['question_id']]
                h=contexts[r['question_id']]['history'];ref=record(h,r['reference']);cur=record(h,r['current']);gold=('left','right','unknown').index(r['gold']);workflow+=r['reference']['seconds']+r['current']['seconds']
                kl=float(np.sum(np.exp(ref)*(ref-cur)));assert abs(kl-r['kl'])<3e-6
                if cfg['arm']=='RL':
                    old=record(h,r['old']);workflow+=r['old']['seconds'];actions=torch.multinomial(torch.tensor(r['old']['logprobs'],dtype=torch.float32).exp(),8,replacement=True,generator=rng).tolist();assert actions==r['actions']
                    rewards=np.array([float(a==gold) for a in actions],np.float32);assert rewards.tolist()==r['rewards'];std=float(rewards.std(ddof=1));adv=(rewards-rewards.mean())/(std+1e-4);assert np.max(np.abs(adv-r['advantages']))<3e-6
                    ratio=np.exp(cur[actions]-old[actions]);task=float(-np.minimum(ratio*adv,np.clip(ratio,.8,1.2)*adv).mean());assert np.max(np.abs(cur-old))<=1e-5;step_variance+=int(std>0);sampled+=8
                else:assert r['actions'] is None;task=float(-cur[gold])
                if i<4:assert np.max(np.abs(cur-ref))<=1e-6
                expected_loss=task+cfg['beta']*kl;loss_error=max(loss_error,abs(expected_loss-r['loss']));assert abs(expected_loss-r['loss'])<4e-6
                workflow+=r['backward_seconds'];step_loss+=r['loss']/4
                if i%4==3:
                    s=steps[i//4];u=i//4+1;lr=cfg['lr']*(u/8 if u<=8 else max(0,(102-u)/94))
                    assert s['step']==u and s['learning_rate']==lr and s['variance_groups']==step_variance and abs(s['loss']-step_loss)<1e-7
                    workflow+=s['optimizer_seconds'];assert abs(workflow-s['model_workflow_seconds'])<1e-5;variance+=step_variance;step_variance=0;step_loss=0.
            last=status['epochs'][-1];assert last['variance_groups']==variance and last['sampled_actions']==sampled and last['reference_sha256']==c['warm_starts'][str(cfg['seed'])]['lora_sha256']
            for summary in status['epochs']:
                ep=root/f"epoch_{summary['epoch']}";tensor_audit(ep,cfg['parameter_order'])
                for probe in read_jsonl(ep/'reload_probe.jsonl'):record(probe['history'],probe['record'])
            completed_train.append(stage['stage'])
        elif cfg['action']=='evaluate':
            for ep in status['epochs']:
                eroot=root/f"epoch_{ep['epoch']}";cp=Path(ep['checkpoint']['path']).parent
                expected_hash=expected_checkpoint_hash(ep['checkpoint'],c)
                assert ep['loaded_lora_sha256']==expected_hash
                probes=read_jsonl(cp/'reload_probe.jsonl') if (cp/'reload_probe.jsonl').exists() else []
                reloads=read_jsonl(eroot/'reload.jsonl');assert len(probes)==len(reloads)
                for a,b in zip(probes,reloads):record(a['history'],b['record']);assert max(abs(x-y) for x,y in zip(a['record']['logprobs'],b['record']['logprobs']))<=1e-5
                if not ep['raw_sha256']:continue
                assert sha256(eroot/'raw.jsonl')==ep['raw_sha256'];rr=read_jsonl(eroot/'raw.jsonl');groups=defaultdict(list);assert len(rr)==104 and len({r['question_id'] for r in rr})==104
                assert {r['question_id'] for r in rr}=={r['question_id'] for r in read_jsonl(ART/'dev.jsonl')}
                for row in rr:
                    q=row['question_id'];selected='T' if routes[q]['decision']['call'] else 'D';history(q,row['history'],row['tool'],selected);logp=record(row['history'],row['record']);assert row['semantic_answer']==('left','right','unknown')[int(np.argmax(logp))]
                    groups[items[q]['source_group']].append(row['semantic_answer']==labels[q])
                counts=dict(n=104,correct=sum(sum(v) for v in groups.values()),pair_n=52,pairs=sum(all(v) for v in groups.values()));assert counts==ep['metrics'];all_eval[str(eroot.resolve())]=counts
    if (ART/'selection.json').exists():
        sel=json.loads((ART/'selection.json').read_text());table=json.loads((ART/'candidates.json').read_text())['rows']
        assert sel['table_sha256']==sha256(ART/'candidates.json')
        for arm in ('RL','SFT'):
            best=sorted([v for v in table if v['arm']==arm],key=lambda v:(-v['pairs'],-v['correct'],v['epoch'],v['lr'],-v['beta']))[0];assert best==sel['selected'][arm]
            for v in table:
                assert all_eval[str((Path(v['evaluation'])/f"epoch_{v['epoch']}").resolve())]['correct']==v['correct']
    endpoint={};ep=run/'endpoint';es=json.loads((ep/'status.json').read_text()) if (ep/'status.json').exists() else {}
    if es.get('status')=='complete':
        assert all(f'repeat_{a}_{s}' in completed_train for a in ('RL','SFT') for s in SEEDS)
        freeze=json.loads((ART/'endpoint_freeze.json').read_text());assert len(freeze['models'])==10
        assert sha256(ep/'raw.jsonl')==es['raw_sha256'] and sha256(ep/'routes.jsonl')==es['routes_sha256'] and sha256(ep/'events.jsonl')==es['events_sha256']
        rr=read_jsonl(ep/'raw.jsonl');live=read_jsonl(ep/'routes.jsonl');held=read_jsonl(ART/'endpoint.jsonl');head=json.loads((ART/'router.json').read_text());projection=np.load(parent.ART/'projection.npy')
        assert len(rr)==2160 and len({(r['question_id'],r['arm'],r['mode']) for r in rr})==2160
        assert [v['question_id'] for v in live]==[v['question_id'] for v in held]
        ev=defaultdict(list)
        for e in read_jsonl(ep/'events.jsonl'):ev[e['question_id']].append(e)
        live_by={v['question_id']:v for v in live};physical={};cells=defaultdict(list)
        for route in live:
            q=route['question_id'];feat=route['feature'];assert feat['history']==decision_history(items[q]) and feat['input_ids']==tokens(feat['history']);assert sha256(feat['hidden_path'])==feat['hidden_sha256']
            hidden=np.load(feat['hidden_path']).astype(float);hidden/=max(np.linalg.norm(hidden),1e-12);logits=np.asarray(feat['side_logits']);pr=np.exp(logits-logits.max());pr/=pr.sum()
            x=np.r_[hidden@projection,pr,np.exp(logits-feat['log_normalizer']).sum(),-(pr*np.log(np.maximum(pr,1e-30))).sum(),float('画面' in items[q]['question']),float('其自身' in items[q]['question'] or '身体' in items[q]['question'])]
            assert np.max(np.abs(x-feat['features']))<1e-12
            z=np.clip((x[head['columns']]-head['mean'])/head['std'],-8,8);score=float(z@head['weight']+head['bias']);assert abs(score-route['decision']['score'])<1e-12 and route['decision']['call']==(score>0)
            events=ev[q];assert [e['kind'] for e in events]==['feature_start','decision']+(['tool_request','tool_result'] if score>0 else [])+['answer_start','answer_end']*30
            assert all(a['monotonic']<=b['monotonic'] for a,b in zip(events,events[1:]))
        for row in rr:
            q=row['question_id'];route=live_by[q]['decision'];assert row['decision']==route
            selected='D' if row['mode']=='D' or not route['call'] else ('T' if row['mode']=='R' else 'O');assert row['selected']==selected
            tool=row['tool'];history(q,row['history'],tool,selected)
            if tool:
                path=tool['actual_record'];assert tool['cache_hits']==0 and tool['execution_mode']=='actual_on_demand';assert sha256(path)==tool['actual_sha256']
                raw=json.loads(Path(path).read_text());assert raw['question']==items[q]['question'] and raw['image_sha256']==items[q]['image_sha256'];assert raw['tool']['tool_calls']==tool['current_backend_calls']
                if path in physical:assert physical[path]==tool
                physical[path]=tool
            logp=record(row['history'],row['record']);assert row['semantic_answer']==('left','right','unknown')[int(np.argmax(logp))];assert row['deployment_tool_requests']==int(selected!='D');cells[row['arm']+'/'+row['mode']].append(row)
        reported=json.loads((ART/'results/results.json').read_text())
        for key,rows in cells.items():
            groups=defaultdict(list)
            for row in rows:groups[row['source_group']].append(int(row['semantic_answer']==labels[row['question_id']]))
            counts=dict(correct=sum(sum(v) for v in groups.values()),pairs=sum(all(v) for v in groups.values()),calls=sum(r['deployment_tool_requests'] for r in rows));assert len(rows)==72 and len(groups)==36 and all(len(v)==2 for v in groups.values())
            assert all(counts[k]==reported['metrics'][key][k] for k in counts);endpoint[key]=counts
        assert len(physical)==es['physical_requests']==reported['physical_requests']
        # Independent source bootstrap: retain the same sources across seed pairs.
        sources=sorted({r['source_group'] for r in held});rng=np.random.default_rng(20261123)
        draw=rng.integers(0,len(sources),size=(2000,len(sources)))
        def matrix(key):
            groups=defaultdict(list)
            for row in cells[key]:groups[row['source_group']].append(float(row['semantic_answer']==labels[row['question_id']]))
            return np.array([groups[g] for g in sources])
        aa=np.array([matrix(f'RL_{seed}/R') for seed in SEEDS])
        for name in ('Init','SFT','W','D','RO'):
            bb=np.array([matrix('Init/R' if name=='Init' else f'{name}_{seed}/R' if name in ('SFT','W') else f'RL_{seed}/{name}') for seed in SEEDS])
            dp=(np.all(aa,axis=2).astype(float)-np.all(bb,axis=2).astype(float)).mean(axis=0)
            dq=(aa-bb).mean(axis=(0,2));v=reported['comparisons'][name]
            assert abs(v['mean_pair_gain']-dp.sum())<1e-9 and abs(v['mean_question_gain']-dq.sum()*2)<1e-9
            for key,delta in [('pair_delta_ci95',dp),('question_delta_ci95',dq)]:
                ci=np.quantile(np.mean(delta[draw],axis=1),[.025,.975]);assert np.max(np.abs(ci-v[key]))<1e-12

    result=dict(status='passed',protocol_sha256=sha256(ART/'protocol.json'),controller_sha256=sha256(run/'controller.json'),records_checked=forward_count,unique_input_histories=len(token_cache),distribution_max_error=distribution_error,loss_max_error=loss_error,weights_verified=weights,completed_training=completed_train,endpoint_counts=endpoint,endpoint_complete=es.get('status')=='complete',seconds=time.perf_counter()-tick,evidence_verified=False)
    write_json(ART/'delivery_audit.json',result);return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--artifact-root');args=ap.parse_args();
    if args.artifact_root:ART=Path(args.artifact_root).resolve()
    print(json.dumps(audit(args.run),ensure_ascii=False),flush=True)
