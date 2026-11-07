"""Frozen categorical LoRA arithmetic with full-pool schedules and saved epochs.

Called by answer_bandit_v2 train/evaluate. Input: fixed Init, routes and seed;
output: actual sample/probability/gradient records, saved epoch adapters, and
separate-process reload plus dev evaluation. No endpoint access occurs here.
"""
import gc
import json
from pathlib import Path
import time
import numpy as np
from .answer_bandit_v2 import ART,setup,order_ids,learning_rate
from . import answer_bandit as prior
from .io import read_jsonl,write_json,write_jsonl,sha256
from .pipeline_resources import Replay
from .pipeline_training import load_trainable,activate,named_hash,saved_hash,advantages
from .pipeline_v1 import Policy,load_policy
from .visual_sft_eval import checkpoint_identity


def objective(current,old,reference,actions,adv,beta):
    import torch
    ratio=(current[actions]-old[actions]).exp();a=torch.as_tensor(adv,device=current.device)
    task=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()
    kl=(reference.exp()*(reference-current)).sum()
    return task+beta*kl,task,kl


def forward(policy,history):
    logp,record=prior.forward(policy,history)
    image_id=policy.model.config.image_token_id
    record['visual_tokens']=record['input_ids'].count(image_id)
    return logp,record


def train(args):
    import torch
    p,f,c,out,cfg=setup(args,'train');updates=0
    try:
        if args.epochs not in (1,2,3) or args.lr not in (3e-6,1e-5,3e-5) or args.beta not in (.005,.02):raise ValueError('unregistered config')
        q=dict(p,seed=args.seed,initial_adapter=c['initial_adapter'],initial_trainable_sha256=c['initial_lora_sha256'])
        model,processor,named=load_trainable(q,True);policy=Policy(model,processor)
        initial={n:v.detach().float().cpu().clone() for n,v in named.items()}
        cfg.update(arm=args.arm,smoke=args.smoke,lr=args.lr,beta=args.beta,seed=args.seed,epochs=args.epochs,
            initial_lora_sha256=named_hash(named),parameter_order=list(named));write_json(out/'config.json',cfg)
        provider=Replay(p);routes={r['question_id']:r for r in read_jsonl(ART/'routes.jsonl')};items=read_jsonl(ART/'train.jsonl');by={r['question_id']:r for r in items}
        # Freeze the known v1 smoke IDs, not examples chosen after viewing rewards.
        smoke_ids=[r['question_id'] for r in read_jsonl(prior.ART/'train.jsonl')[:8]]
        ids=smoke_ids if args.smoke else sorted(by)
        labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels']) if r['question_id'] in by}
        prepared={}
        for qid in ids:
            item=by[qid]
            if sha256(item['image'])!=item['image_sha256']:raise ValueError('image changed')
            call=routes[qid]['decision']['call'];h,tool=prior.context(item,'T' if call else 'D',provider,out);prepared[qid]=(item,h,tool)
        write_jsonl(out/'contexts.jsonl',[dict(question_id=qid,history=h,tool=t) for qid,(i,h,t) in prepared.items()])
        generator=torch.Generator(device='cpu').manual_seed(args.seed)
        optimizer=torch.optim.AdamW(named.values(),lr=args.lr,weight_decay=0.,betas=(.9,.999),eps=1e-8);optimizer.zero_grad(set_to_none=True)
        variance=sampled=positive=nonzero=task_steps=0;workflow=0.;max_drift=0.;epochs=[];input_count=visual_count=0;start=time.monotonic()
        with (out/'records.jsonl').open('x') as records,(out/'steps.jsonl').open('x') as steps:
            for epoch in range(1,2 if args.smoke else args.epochs+1):
                order=smoke_ids if args.smoke else order_ids(items,args.seed,epoch)
                for offset in range(0,len(order),4):
                    step_var=0;loss_sum=task_sum=kl_sum=0.
                    for position,qid in enumerate(order[offset:offset+4]):
                        item,h,tool=prepared[qid];gold=prior.SIDES.index(labels[qid]);activate(model,'default');model.eval()
                        old_rec=actions=rewards=adv=None;std=None
                        if args.arm=='RL':
                            with torch.no_grad():old,old_rec=forward(policy,h)
                            actions=torch.multinomial(old.exp().cpu(),8,replacement=True,generator=generator).tolist()
                            rewards=[float(a==gold) for a in actions];adv,std=advantages(rewards);step_var+=int(std>0);sampled+=8;workflow+=old_rec['seconds']
                        activate(model,'reference');model.eval()
                        with torch.no_grad():reference,ref_rec=forward(policy,h)
                        activate(model,'default');model.train();current,cur_rec=forward(policy,h)
                        workflow+=ref_rec['seconds']+cur_rec['seconds']
                        if args.arm=='RL':
                            drift=float((current.detach()-old).abs().max());max_drift=max(max_drift,drift)
                            if drift>1e-5:raise ValueError('sampling/update probability drift')
                            loss,task,kl=objective(current,old,reference,actions,adv,args.beta)
                        else:
                            task=-current[gold];kl=(reference.exp()*(reference-current)).sum();loss=task+args.beta*kl
                        if updates==0 and float((current.detach()-reference).abs().max())>1e-6:raise ValueError('initial reference mismatch')
                        torch.cuda.synchronize();tick=time.perf_counter();(loss/4).backward();torch.cuda.synchronize();backward=time.perf_counter()-tick;workflow+=backward
                        row=dict(step=updates+1,epoch=epoch,offset=position,question_id=qid,gold=prior.SIDES[gold],old=old_rec,reference=ref_rec,current=cur_rec,
                            actions=actions,rewards=rewards,advantages=adv,reward_std=std,loss=float(loss.detach()),task_loss=float(task.detach()),kl=float(kl.detach()),backward_seconds=backward)
                        records.write(json.dumps(row)+'\n');records.flush()
                        loss_sum+=row['loss']/4;task_sum+=row['task_loss']/4;kl_sum+=row['kl']/4
                        for rec in (old_rec,ref_rec,cur_rec):
                            if rec:input_count+=len(rec['input_ids']);visual_count+=rec['visual_tokens']
                    updates+=1;lr=learning_rate(updates,args.lr)
                    for group in optimizer.param_groups:group['lr']=lr
                    tick=time.perf_counter();norm=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.,error_if_nonfinite=True));optimizer.step();optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();optsec=time.perf_counter()-tick;workflow+=optsec
                    variance+=step_var;positive+=int(norm>0 and lr>0);nonzero+=int(lr>0);task_steps+=int(step_var>0 and lr>0) if args.arm=='RL' else int(lr>0)
                    row=dict(step=updates,epoch=epoch,learning_rate=lr,loss=loss_sum,task_loss=task_sum,mean_kl=kl_sum,gradient_norm=norm,variance_groups=step_var,optimizer_seconds=optsec,model_workflow_seconds=workflow)
                    steps.write(json.dumps(row)+'\n');steps.flush();write_json(out/'status.json',dict(status='training',**row));print(json.dumps(row),flush=True)
                activate(model,'default');final=named_hash(named);ref={n.replace('.reference.','.default.'):v for n,v in model.named_parameters() if '.reference.' in n}
                if named_hash(ref)!=c['initial_lora_sha256']:raise ValueError('reference mutated')
                eout=out/f'epoch_{epoch}';eout.mkdir();model.save_pretrained(eout/'adapter',selected_adapters=['default']);processor.save_pretrained(eout/'adapter')
                serialized=saved_hash(eout/'adapter/adapter_model.safetensors',list(named))
                if serialized!=final:raise ValueError('serialized parameters mismatch')
                delta=sum(float((v.detach().float().cpu()-initial[n]).abs().sum()) for n,v in named.items())
                model.eval();probe=[]
                for qid in ids[:4]:
                    h=prepared[qid][1]
                    with torch.no_grad():_,rec=forward(policy,h)
                    probe.append(dict(question_id=qid,history=h,record=rec))
                write_jsonl(eout/'reload_probe.jsonl',probe)
                summary=dict(epoch=epoch,updates=updates,arm=args.arm,seed=args.seed,lr=args.lr,beta=args.beta,smoke=args.smoke,
                    initial_lora_sha256=c['initial_lora_sha256'],final_lora_sha256=final,reference_sha256=named_hash(ref),parameter_l1_change=delta,
                    adapter=checkpoint_identity(eout/'adapter'),positive_gradient_steps=positive,nonzero_lr_steps=nonzero,correctness_signal_steps=task_steps,
                    variance_groups=variance,sampled_actions=sampled,model_workflow_seconds=workflow,input_tokens_all_explicit_forwards=input_count,visual_tokens_all_explicit_forwards=visual_count,
                    effective_update=delta>0 and positive>0 and (args.arm!='RL' or variance>0),sampling_logprob_drift=max_drift,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                    probe_sha256=sha256(eout/'reload_probe.jsonl'),evidence_verified=False)
                write_json(eout/'training.json',summary);epochs.append(summary)
        result=dict(status='complete',epochs=epochs,updates=updates,wall_seconds=time.monotonic()-start,records_sha256=sha256(out/'records.jsonl'),steps_sha256=sha256(out/'steps.jsonl'),contexts_sha256=sha256(out/'contexts.jsonl'))
        write_json(out/'training.json',result);write_json(out/'status.json',result)
        if args.smoke and not epochs[-1]['effective_update']:raise RuntimeError('smoke lacks reward variance or update')
        return result
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',updates=updates,error=repr(exc)));raise


def score(rows,items,labels):
    by={r['question_id']:r for r in rows}
    if len(by)!=len(rows) or set(by)!={r['question_id'] for r in items}:raise ValueError('score denominator')
    from collections import defaultdict
    pairs=defaultdict(list)
    for item in items:pairs[item['source_group']].append(by[item['question_id']]['semantic_answer']==labels[item['question_id']])
    if any(len(v)!=2 for v in pairs.values()):raise ValueError('incomplete pair')
    return dict(n=len(items),correct=sum(sum(v) for v in pairs.values()),pair_n=len(pairs),pairs=sum(all(v) for v in pairs.values()))


def evaluate(args):
    import torch
    p,f,c,out,cfg=setup(args,'evaluate');items=read_jsonl(ART/'dev.jsonl');provider=Replay(p)
    routes={r['question_id']:r['decision'] for r in read_jsonl(ART/'routes.jsonl')};labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels']) if r['question_id'] in {x['question_id'] for x in items}}
    paths=[None]
    if args.train_dir:
        source=Path(args.train_dir);state=json.loads((source/'status.json').read_text())
        if state['status']!='complete':raise ValueError('incomplete training')
        paths=[source/f"epoch_{v['epoch']}" for v in state['epochs']]
        if args.final_only:paths=paths[-1:]
    summaries=[]
    try:
        for epath in paths:
            training=json.loads((epath/'training.json').read_text()) if epath else None
            checkpoint=training['adapter'] if training else c['initial_adapter']
            if checkpoint_identity(checkpoint['path'])!=checkpoint:raise ValueError('checkpoint changed')
            policy=load_policy(p,checkpoint['path']);actual=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
            if actual!=(training['final_lora_sha256'] if training else c['initial_lora_sha256']):raise ValueError('loaded LoRA mismatch')
            epoch=training['epoch'] if training else 0;eout=out/f'epoch_{epoch}';eout.mkdir();errors=[];probes=[]
            if training:
                for r in read_jsonl(epath/'reload_probe.jsonl'):
                    with torch.no_grad():_,rec=forward(policy,r['history'])
                    if rec['input_ids']!=r['record']['input_ids']:raise ValueError('reload input mismatch')
                    err=max(abs(a-b) for a,b in zip(rec['logprobs'],r['record']['logprobs']));errors.append(err);probes.append(dict(question_id=r['question_id'],record=rec,error=err))
                if max(errors)>1e-5:raise ValueError('reload probability mismatch')
            write_jsonl(eout/'reload.jsonl',probes)
            rows=[]
            # Smoke evaluates only its reload probe; never use dev to pass smoke.
            if not args.smoke:
                for item in items:
                    decision=routes[item['question_id']];h,tool=prior.context(item,'T' if decision['call'] else 'D',provider,out)
                    with torch.no_grad():_,rec=forward(policy,h)
                    row=dict(question_id=item['question_id'],source_group=item['source_group'],history=h,tool=tool,decision=decision,record=rec,semantic_answer=prior.SIDES[int(np.argmax(rec['logprobs']))])
                    rows.append(row)
                write_jsonl(eout/'raw.jsonl',rows)
            end=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
            if end!=actual:raise ValueError('evaluation mutated adapter')
            summary=dict(epoch=epoch,checkpoint=checkpoint,loaded_lora_sha256=actual,reload_error=max(errors,default=0.),metrics=score(rows,items,labels) if rows else None,raw_sha256=sha256(eout/'raw.jsonl') if rows else None)
            write_json(eout/'status.json',dict(status='complete',**summary));summaries.append(summary)
            del policy;gc.collect();torch.cuda.empty_cache()
        result=dict(status='complete',epochs=summaries,smoke=args.smoke);write_json(out/'status.json',result);return result
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',error=repr(exc)));raise
