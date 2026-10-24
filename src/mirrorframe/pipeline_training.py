"""One-round two-segment GRPO and wall-clock-matched additional SFT.

Called by pipeline_v1 rl|sft. Both independently reload the accepted Agent.
Inputs: frozen train-only inputs/targets, actual on-policy sampled token IDs.
Outputs: immutable rollouts, old/reference probabilities, optimizer records,
update/reload evidence and final language LoRA. No partial training resume.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import time
from .io import read_jsonl, write_json, sha256
from .pipeline_resources import ART, ROOT, read_protocol, Replay
from .pipeline_v1 import Policy, rollout, utc_id, available_gpu
from .visual_training import claim_gpu, lr_factor
from .visual_sft_eval import checkpoint_identity
from .trajectory_dialogue import masked_batch


def reward(record,gold):
    if gold not in ('left','right'):raise ValueError('only accepted side labels')
    return float(record['reason'] is None and record['semantic_answer']==gold)-.02*record['tool_requests']


def advantages(rewards):
    import torch
    r=torch.tensor(rewards,dtype=torch.float32)
    std=r.std(correction=1)
    return ((r-r.mean())/(std+1e-4)).tolist(),float(std)


def objective(current,old,reference,advantage,epsilon=.2,beta=.02):
    import torch
    ratio=(current-old).exp()
    delta=reference-current
    kl=delta.exp()-delta-1
    loss=-torch.minimum(ratio*advantage,ratio.clamp(1-epsilon,1+epsilon)*advantage)+beta*kl
    return loss,kl,ratio


def named_hash(named):
    h=hashlib.sha256()
    for name,value in named.items():
        h.update(name.encode());h.update(value.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def load_trainable(p,reference):
    import torch
    from transformers import AutoProcessor,AutoModelForImageTextToText,set_seed
    from peft import PeftModel
    set_seed(p['seed']);torch.set_num_threads(4)
    if checkpoint_identity(p['initial_adapter']['path'])!=p['initial_adapter']:raise ValueError('Agent changed')
    processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144
    base=AutoModelForImageTextToText.from_pretrained(p['model'],local_files_only=True,
        dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    model=PeftModel.from_pretrained(base,p['initial_adapter']['path'],is_trainable=True)
    if reference:
        # PEFT load_adapter adds BF16 layers then casts *after* loading. Promote
        # before loading to avoid rounding the FP32 Agent checkpoint through BF16.
        import copy
        model.add_adapter('reference',copy.deepcopy(model.peft_config['default']))
        for name,value in model.named_parameters():
            if '.reference.' in name:value.data=value.data.float()
        model.load_adapter(p['initial_adapter']['path'],adapter_name='reference',is_trainable=False)
    activate(model,'default')
    cfg=model.peft_config['default']
    if (cfg.r,cfg.lora_alpha,cfg.lora_dropout)!=(8,16,0):raise ValueError('LoRA mismatch')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    named={n:v for n,v in model.named_parameters() if v.requires_grad}
    if any('lora_' not in n or 'visual' in n for n in named):raise ValueError('non-language LoRA trainable')
    if named_hash(named)!=p['initial_trainable_sha256']:raise ValueError('not common Agent initialization')
    if reference:
        ref={n.replace('.reference.','.default.'):v for n,v in model.named_parameters() if '.reference.' in n}
        if named_hash(ref)!=p['initial_trainable_sha256']:raise ValueError('reference is not Agent')
    return model,processor,named


def activate(model,name):
    model.set_adapter(name)
    for n,v in model.named_parameters():
        v.requires_grad_('lora_' in n and '.default.' in n and name=='default')


def saved_hash(path,order):
    from safetensors import safe_open
    with safe_open(path,framework='pt',device='cpu') as f:
        stored={k.replace('.lora_A.weight','.lora_A.default.weight').replace('.lora_B.weight','.lora_B.default.weight'):f.get_tensor(k) for k in f.keys()}
    if set(stored)!=set(order):raise ValueError('saved tensor names differ')
    return named_hash({k:stored[k] for k in order})


def train(args):
    import torch
    p=read_protocol();is_rl=args.action=='rl'
    out=Path(args.output or ROOT/'artifacts/runs'/utc_id(args.action)).resolve()
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'status.json',dict(status='starting',host=os.uname().nodename,pid=os.getpid()))
    try:
        write_json(out/'gpu.json',claim_gpu(args.gpu or available_gpu()))
        from .provenance import snapshot
        config=dict(protocol_sha256=sha256(ART/'protocol.json'),initial_adapter=p['initial_adapter'],
            action=args.action,smoke=args.smoke,host=os.uname().nodename,pid=os.getpid(),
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
        if is_rl:summary=run_rl(p,out,model,processor,named,optimizer,args.smoke)
        else:summary=run_sft(p,out,model,processor,named,optimizer,args.smoke,args.budget_from)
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
    ids=p['live_ids'][:8] if smoke else p['train_order']
    items=[all_items[k] for k in ids]
    if any(r['split'] not in ('old_train','new_train') for r in items):raise ValueError('evaluation leak')
    labels={r['question_id']:r for r in read_jsonl(p['labels']) if r['question_id'] in ids}
    for r in items:
        if labels[r['question_id']]['question_version']!=r['question_version'] or not labels[r['question_id']]['accepted']:
            raise ValueError('unaccepted/mismatched label')
    from .pipeline_v1 import OnlineTool
    provider=OnlineTool(p,out) if smoke else Replay(p)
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
                    record['reward']=reward(record,labels[item['question_id']]['semantic_answer'])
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
            lr=1e-6*lr_factor(updates,320,8)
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


def run_sft(p,out,model,processor,named,optimizer,smoke,budget_from):
    import torch
    from .visual_agent_training import validate
    rows=read_jsonl(p['dataset']);validate(rows)
    if smoke:budget=None;total_steps=320;step_estimate=None
    else:
        if not budget_from:raise ValueError('SFT requires frozen RL time budget')
        budget_spec=json.loads(Path(budget_from).read_text())
        budget=float(budget_spec['budget_seconds']);step_estimate=float(budget_spec['sft_smoke_seconds_per_step'])
        if budget<=0 or step_estimate<=0:raise ValueError('invalid time budget')
        total_steps=max(9,math.ceil(budget/step_estimate))
        write_json(out/'budget.json',dict(source=str(Path(budget_from).resolve()),sha256=sha256(budget_from),
            budget_seconds=budget,schedule_total_steps=total_steps,**{'smoke_seconds_per_step':step_estimate}))
    model.train();model.config.use_cache=False
    count=updates=positive=nonzero=tokens=inputs=visuals=0;workflow=0.;started=time.perf_counter()
    with (out/'steps.jsonl').open('x') as stream:
        while True:
            tick=time.perf_counter();records=[]
            for _ in range(8):
                row=rows[count%len(rows)];batch,mask=masked_batch(processor,row['history'],row['target'])
                input_count=batch['input_ids'].shape[1]
                visual=int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2)
                loss=model(**batch.to(model.device)).loss
                if not torch.isfinite(loss):raise RuntimeError('nonfinite SFT loss')
                (loss*row['weight']/8).backward();count+=1
                tokens+=mask['supervised_tokens'];inputs+=mask['prefix_tokens'];visuals+=visual
                records.append(dict(micro_step=count,question_id=row['question_id'],task=row['task'],weight=row['weight'],
                    loss=float(loss.detach()),prefix_tokens=mask['prefix_tokens'],supervised_tokens=mask['supervised_tokens'],input_tokens=input_count,visual_tokens=visual))
            updates+=1
            lr=1e-6*lr_factor(min(updates,total_steps),total_steps,8)
            for opt in optimizer.param_groups:opt['lr']=lr
            grad=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.,error_if_nonfinite=True))
            optimizer.step();optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();workflow+=time.perf_counter()-tick
            positive+=int(grad>0 and lr>0);nonzero+=int(lr>0)
            entry=dict(optimizer_step=updates,learning_rate=lr,gradient_norm=grad,workflow_seconds=workflow,microbatches=records)
            stream.write(json.dumps(entry)+'\n');stream.flush();write_json(out/'status.json',dict(status='training',**entry));print(json.dumps(entry),flush=True)
            if smoke and updates>=2:break
            if not smoke and workflow+step_estimate/2>=budget:break
    return dict(optimizer_steps=updates,micro_steps=count,nonzero_lr_updates=nonzero,positive_gradient_steps=positive,
        workflow_seconds=workflow,wall_seconds=time.perf_counter()-started,seconds_per_step=workflow/updates,
        budget_seconds=budget,budget_delta_seconds=workflow-budget if budget else None,supervised_tokens=tokens,
        input_tokens=inputs,visual_tokens=visuals,round_exposures=count/2560,steps_sha256=sha256(out/'steps.jsonl'))
