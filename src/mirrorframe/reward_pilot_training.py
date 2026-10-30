"""Small reward ablation using the frozen exact-prefix GRPO arithmetic.

Called by reward_pilot train; reads versioned 64-question protocol and existing
Agent/replay resources, writes isolated smoke/formal adapters and real records.
The run loop is copied from pipeline_training, with only reward/schedule/subset
changed; the historical module is untouched. No checkpoint resume is supported.
"""
import json
import math
import os
from pathlib import Path
import time
from .io import read_jsonl,write_json,sha256
from .pipeline_resources import ART,ROOT,Replay
from .pipeline_v1 import Policy,rollout,utc_id,available_gpu
from .visual_training import claim_gpu,lr_factor
from .pipeline_training import (advantages,objective,named_hash,load_trainable,
    activate,saved_hash)
from .reward_pilot import PILOT,read_pilot


def reward(record,gold,penalty):
    if gold not in ('left','right') or penalty not in (0.,.02):
        raise ValueError('invalid reward specification')
    return float(record['reason'] is None and record['semantic_answer']==gold)-penalty*record['tool_requests']


def train(args):
    import torch
    p=read_pilot();is_rl=True
    p=dict(p,call_penalty=.02 if args.arm=='cost' else 0.)
    if args.smoke:p['train_order']=p['train_order'][:8]
    out=Path(args.output or ROOT/'artifacts/runs'/utc_id(args.action)).resolve()
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'status.json',dict(status='starting',host=os.uname().nodename,pid=os.getpid()))
    try:
        write_json(out/'gpu.json',claim_gpu(args.gpu or available_gpu()))
        from .provenance import snapshot
        config=dict(protocol_sha256=sha256(PILOT/'protocol.json'),initial_adapter=p['initial_adapter'],
            action=args.action,arm=args.arm,call_penalty=p['call_penalty'],smoke=args.smoke,host=os.uname().nodename,pid=os.getpid(),
            command=list(__import__('sys').argv),provenance=snapshot(out,p['model']),resume_supported=False)
        tick=time.perf_counter();model,processor,named=load_trainable(p,is_rl)
        config['model_load_seconds']=time.perf_counter()-tick
        config['generation_config']=model.generation_config.to_dict()
        initial={n:v.detach().float().cpu().clone() for n,v in named.items()}
        write_json(out/'initialization.json',dict(initial_adapter=p['initial_adapter'],initial_trainable_sha256=named_hash(named),
            trainable_parameter_order=list(named),trainable_parameters=sum(v.numel() for v in named.values()),
            frozen_reference_sha256=p['initial_trainable_sha256'] if is_rl else None,new_optimizer=True))
        optimizer=torch.optim.AdamW(named.values(),lr=1e-6,weight_decay=.01,betas=(.9,.999),eps=1e-8)
        optimizer.zero_grad(set_to_none=True)
        write_json(out/'config.json',config)
        torch.cuda.reset_peak_memory_stats()
        summary=run_rl(p,out,model,processor,named,optimizer,args.smoke)
        activate(model,'default')
        final=named_hash(named)
        delta=sum(float((v.detach().float().cpu()-initial[n]).abs().sum()) for n,v in named.items())
        summary.update(initial_trainable_sha256=p['initial_trainable_sha256'],final_trainable_sha256=final,
            parameter_l1_change=delta,peak_gpu_bytes=torch.cuda.max_memory_allocated(),evidence_verified=False)
        if is_rl:
            ref={n.replace('.reference.','.default.'):v for n,v in model.named_parameters() if '.reference.' in n}
            summary['final_reference_sha256']=named_hash(ref)
            if summary['final_reference_sha256']!=p['initial_trainable_sha256']:raise ValueError('reference mutated')
        model.save_pretrained(out/'adapter',selected_adapters=['default']);processor.save_pretrained(out/'adapter')
        summary['adapter_sha256']={f.name:sha256(f) for f in (out/'adapter').iterdir() if f.is_file()}
        summary['saved_reload_sha256']=saved_hash(out/'adapter/adapter_model.safetensors',list(named))
        if summary['saved_reload_sha256']!=final:raise ValueError('serialized adapter mismatch')
        summary['effective_update']=bool(delta>0 and summary['positive_gradient_steps']>0 and summary['nonzero_lr_updates']>0)
        summary['status']='smoke_complete' if args.smoke else 'training_complete'
        if not summary['effective_update']:summary['status']='no_effective_update'
        write_json(out/'training.json',summary);write_json(out/'status.json',summary)
        if args.smoke and not summary['effective_update']:raise RuntimeError('smoke had no effective update')
        return summary
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',error=repr(exc),partial_preserved=True));raise


def run_rl(p,out,model,processor,named,optimizer,smoke):
    import torch
    all_items={r['question_id']:r for r in read_jsonl(ART/'inputs.jsonl')}
    ids=p['train_order']
    items=[all_items[k] for k in ids]
    if any(r['split'] not in ('old_train','new_train') for r in items):raise ValueError('evaluation leak')
    labels={r['question_id']:r for r in read_jsonl(p['labels']) if r['question_id'] in ids}
    for r in items:
        if labels[r['question_id']]['question_version']!=r['question_version'] or not labels[r['question_id']]['accepted']:
            raise ValueError('unaccepted/mismatched label')
    from .pipeline_v1 import OnlineTool
    provider=Replay(p)
    policy=Policy(model,processor,sampling=True)
    positive=nonzero=zero_groups=updates=rollouts=tokens=inputs=visuals=0
    workflow=dispatch=score_seconds=update_seconds=generate_seconds=logging_seconds=0.
    pass_costs={k:dict(input_tokens=0,generated_tokens=0,visual_tokens=0,image_encodings=0) for k in ("generation","old_score","reference_score","update")}
    def charge(kind,turn):
        r=turn["raw"];d=pass_costs[kind]
        d["input_tokens"]+=r["input_tokens"]*r["generated_tokens"]+r["generated_tokens"]*(r["generated_tokens"]-1)//2
        d["generated_tokens"]+=r["generated_tokens"]
        d["visual_tokens"]+=r["visual_tokens"] if kind=="generation" else r["visual_tokens_per_pass"]*r["generated_tokens"]
        d["image_encodings"]+=r["image_encodings"] if kind=="generation" else r["images_per_pass"]*r["generated_tokens"]
    started=time.perf_counter();max_alignment=0.;initial_kl_max=0.
    with (out/'rollouts.jsonl').open('x') as raw_stream,(out/'steps.jsonl').open('x') as steps:
        for offset in range(0,len(items),4):
            group=[]
            activate(model,'default');model.eval()
            for item in items[offset:offset+4]:
                question_group=[]
                for j in range(4):
                    record=rollout(policy,item['image'],item['question'],'DYNAMIC',provider)
                    record.update(question_id=item['question_id'],rollout=j,optimizer_step=updates+1)
                    record['reward']=reward(record,labels[item['question_id']]['semantic_answer'],p['call_penalty'])
                    with (out/'sampled.jsonl').open('a') as sampled:
                        sampled.write(json.dumps(record,ensure_ascii=False)+'\n')
                    # Recompute old probabilities before any parameter update.
                    for turn in record['turns']:
                        tick=time.perf_counter()
                        with torch.no_grad():old=policy.logprobs(turn)
                        torch.cuda.synchronize();score_seconds+=time.perf_counter()-tick
                        old_values=old.tolist();sampling=turn['raw']['sampling_logprobs']
                        alignment=max(abs(a-b) for a,b in zip(old_values,sampling))
                        max_alignment=max(max_alignment,alignment)
                        turn['old_logprobs']=old_values;turn['sampling_alignment_max_abs']=alignment
                        charge('generation',turn);charge('old_score',turn)
                        # Explicit finite smoke tolerance; large drift blocks formal execution.
                        if not math.isfinite(alignment) or alignment>1e-5:raise ValueError('sampling/logprob mismatch '+str(alignment))
                    question_group.append(record)
                adv,std=advantages([r['reward'] for r in question_group]);zero_groups+=int(std==0)
                for r,a in zip(question_group,adv):r.update(advantage=a,reward_std=std)
                group.extend(question_group)
            activate(model,'reference');model.eval()
            for record in group:
                for turn in record['turns']:
                    tick=time.perf_counter()
                    with torch.no_grad():ref=policy.logprobs(turn)
                    torch.cuda.synchronize();score_seconds+=time.perf_counter()-tick
                    turn['reference_logprobs']=ref.tolist();charge('reference_score',turn)
                    if updates==0:
                        err=max(abs(a-b) for a,b in zip(turn['old_logprobs'],turn['reference_logprobs']))
                        initial_kl_max=max(initial_kl_max,err)
                        if err>1e-6:raise ValueError('initial reference differs from policy')
            activate(model,'default');model.train();model.config.use_cache=False
            step_loss=step_kl=clip_count=ntok=0.;ratio_drift=0.
            for record in group:
                length=sum(t['raw']['generated_tokens'] for t in record['turns'])
                for turn in record['turns']:
                    tick=time.perf_counter()
                    prepared=policy.scoring_batch(turn)
                    for token_index in range(turn['raw']['generated_tokens']):
                        current=policy.logprobs(turn,token_index,prepared)
                        old=torch.tensor([turn['old_logprobs'][token_index]],device=current.device)
                        reference=torch.tensor([turn['reference_logprobs'][token_index]],device=current.device)
                        loss,kl,ratio=objective(current,old,reference,record['advantage'])
                        ratio_drift=max(ratio_drift,float((ratio.detach()-1).abs().max()))
                        if ratio_drift>1e-5:raise ValueError('train/eval probability drift '+str(ratio_drift))
                        (loss.sum()/length/len(group)).backward()
                        step_loss+=float(loss.detach().sum())/length/len(group)
                        step_kl+=float(kl.detach().sum());clip_count+=float(((ratio.detach()<.8)|(ratio.detach()>1.2)).sum());ntok+=len(current)
                    torch.cuda.synchronize();update_seconds+=time.perf_counter()-tick;charge('update',turn)
                log_tick=time.perf_counter()
                raw_stream.write(json.dumps(record,ensure_ascii=False)+'\n');raw_stream.flush()
                logging_seconds+=time.perf_counter()-log_tick
                rollouts+=1;tokens+=length;inputs+=record['cost']['input_tokens'];visuals+=record['cost']['visual_tokens']
                generate_seconds+=record['cost']['elapsed_seconds']
                dispatch+=record['tool']['dispatch_seconds'] if record['tool'] else 0.
            tick=time.perf_counter()
            updates+=1
            lr=1e-6*lr_factor(updates,16,2)
            for opt in optimizer.param_groups:opt['lr']=lr
            grad=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.,error_if_nonfinite=True))
            optimizer.step();optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize()
            update_seconds+=time.perf_counter()-tick;nonzero+=int(lr>0);positive+=int(grad>0 and lr>0)
            workflow=generate_seconds+score_seconds+update_seconds
            record=dict(optimizer_step=updates,rollouts=rollouts,learning_rate=lr,gradient_norm=grad,
                loss=step_loss,mean_kl=step_kl/ntok,clip_fraction=clip_count/ntok,
                initial_ratio_max_abs_error=ratio_drift,zero_variance_groups=zero_groups,
                rewards=[r['reward'] for r in group],advantages=[r['advantage'] for r in group],
                workflow_seconds=workflow,wall_seconds=time.perf_counter()-started)
            steps.write(json.dumps(record)+'\n');steps.flush();write_json(out/'status.json',dict(status='training',**record))
            print(json.dumps(record),flush=True)
    return dict(optimizer_steps=updates,rollouts=rollouts,question_visits=len(items),nonzero_lr_updates=nonzero,
        positive_gradient_steps=positive,zero_variance_groups=zero_groups,workflow_seconds=workflow,
        rollout_model_seconds=generate_seconds,scoring_seconds=score_seconds,update_seconds=update_seconds,
        tool_dispatch_seconds=dispatch,logging_seconds=logging_seconds,pass_costs=pass_costs,wall_seconds=time.perf_counter()-started,supervised_tokens=tokens,
        input_tokens=inputs,visual_tokens=visuals,sampling_alignment_max_abs=max_alignment,
        initial_reference_logprob_max_abs=initial_kl_max,steps_sha256=sha256(out/'steps.jsonl'),rollouts_sha256=sha256(out/'rollouts.jsonl'))

