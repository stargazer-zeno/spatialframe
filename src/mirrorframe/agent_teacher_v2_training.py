"""Train matched agent_teacher_v2 arms from the identical accepted V640 LoRA.

Called by agent_teacher_v2 training stages. Inputs are 2560 fixed slots with
shared masks; outputs exact target/zero-contribution logs and verified adapters.
Smoke is disposable; formal arms independently reload V640, never smoke.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from collections import Counter
from .io import read_jsonl, write_json, write_jsonl, sha256
from .agent_teacher_v2 import read_protocol as protocol
from .visual_sft_eval import checkpoint_identity
from .visual_training import claim_gpu, lr_factor
from .trajectory_dialogue import masked_batch


def validate(rows):
    if len(rows)!=2560:raise ValueError('expected 2560 slots')
    if len({(r['question_id'],r['task']) for r in rows})!=2560:raise ValueError('duplicate slot')
    for i in range(0,2560,2):
        d,t=rows[i:i+2]
        if d['task']!='decision' or t['task']!='tool_answer' or d['question_id']!=t['question_id']:
            raise ValueError('slot order mismatch')
        if not t['active'] or t['target']['action']!='answer':raise ValueError('tool answer supervision')
        for r in (d,t):
            if r['split'] not in ('old_train','new_train'):raise ValueError('evaluation leak')
            if r['weight']!=int(r['active']):raise ValueError('weight/mask mismatch')
        if len(d['history'])!=1 or [h['role'] for h in t['history']]!=['user','assistant','tool']:
            raise ValueError('history shape')


def backward_slot(model,batch,active,accumulation):
    """Preserve accumulated gradients while inactive slots bypass all-mask CE."""
    import torch
    if not active:
        batch['labels'].fill_(-100)
        return 0.
    loss=model(**batch).loss
    if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
    (loss/accumulation).backward()
    return float(loss.detach())


def train(args):
    p=protocol()
    dataset=Path(args.dataset_dir)
    rows=read_jsonl(dataset/'examples.jsonl')
    identity=json.loads((dataset/'opportunities.json').read_text())
    if identity['arm']!=args.arm:raise ValueError('dataset arm mismatch')
    if sha256(dataset/'examples.jsonl')!=identity['examples_sha256']:raise ValueError('training rows changed')
    validate(rows)
    total_steps=320
    if args.smoke:
        predicates=[lambda r:r['task']=='decision' and r['call'],
                    lambda r:r['task']=='decision' and r['active'] and not r['call'],
                    lambda r:r['task']=='decision' and not r['active'],
                    lambda r:r['task']=='tool_answer' and 'unavailable' in r['history'][-1]['content'][-1]['text']]
        selected=[next(r for r in rows if predicate(r)) for predicate in predicates]
        selected.extend([r for r in rows if r['task']=='tool_answer'][:4])
        rows=selected
    identity.update(optimizer_steps=320)
    output = Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'status.json',dict(status='starting',host=os.uname().nodename,pid=os.getpid()))
    try:
        write_json(output/'gpu.json',claim_gpu(args.gpu))
        from .provenance import snapshot
        provenance = snapshot(output,p['model'])
        write_json(output/'config.json',dict(protocol=p,group=args.arm,smoke=args.smoke,
            input_identity=identity,provenance=provenance,source_commit=subprocess.check_output(
                ['git','rev-parse','HEAD'],text=True).strip(),host=os.uname().nodename,pid=os.getpid(),
            command=list(__import__('sys').argv),resume_supported=False))
        write_jsonl(output/'examples.jsonl',rows)
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText,AutoProcessor,set_seed
        set_seed(p['seed']);torch.set_num_threads(4)
        processor = AutoProcessor.from_pretrained(p['model'],local_files_only=True)
        processor.image_processor.max_pixels = p['max_pixels']
        processor.image_processor.size['longest_edge'] = p['max_pixels']
        model = AutoModelForImageTextToText.from_pretrained(p['model'],local_files_only=True,
            dtype=torch.bfloat16,device_map={'':0},attn_implementation=p['attention'])
        if checkpoint_identity(p['initial_adapter']['path'])!=p['initial_adapter']:
            raise ValueError('V640 adapter changed')
        model=PeftModel.from_pretrained(model,p['initial_adapter']['path'],is_trainable=True)
        if list(model.peft_config)!=['default']:raise ValueError('unexpected stacked adapters')
        cfg=model.peft_config['default']
        if (cfg.r,cfg.lora_alpha,cfg.lora_dropout)!=(8,16,0):raise ValueError('LoRA configuration changed')
        targets=sorted(cfg.target_modules)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads();model.train()
        named = {n:v for n,v in model.named_parameters() if v.requires_grad}
        if any('visual' in n or 'lora_' not in n for n in named):
            raise ValueError('only language LoRA may train')
        initial = {n:v.detach().float().cpu().clone() for n,v in named.items()}
        def parameter_hash():
            h=hashlib.sha256()
            for n,v in named.items():
                h.update(n.encode());h.update(v.detach().float().cpu().numpy().tobytes())
            return h.hexdigest()
        initial_hash = parameter_hash()
        if initial_hash!=p['initial_trainable_sha256']:raise ValueError('actual loaded parameters differ from V640 final')
        write_json(output/'initialization.json',dict(base=p['model'],base_revision=p['model_download']['resolved_revision'],
            seed=p['seed'],initialized_from_adapter=True,initial_adapter=p['initial_adapter'],initial_trainable_sha256=initial_hash,
            trainable_parameters=sum(v.numel() for v in named.values()),lora_targets=targets,
            trainable_parameter_order=list(named)))
        optimizer = torch.optim.AdamW(named.values(),lr=p['learning_rate'],weight_decay=p['weight_decay'],
            betas=tuple(p['betas']),eps=p['eps'],amsgrad=p['amsgrad'])
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        started=time.perf_counter();tokens=inputs=visuals=nonzero=0;nonzero_grad=0;effective=0;loss_sum=0.
        with (output/'steps.jsonl').open('x') as stream:
            for i,row in enumerate(rows,1):
                batch,mask=masked_batch(processor,row['history'],row['target'])
                count=mask['supervised_tokens'];prefix=mask['prefix_tokens']
                ids=batch['input_ids'][0];labels=batch['labels'][0]
                if not torch.all(labels[:prefix] == -100) or not torch.equal(labels[prefix:],ids[prefix:]):
                    raise ValueError('assistant-only mask mismatch')
                text=processor.tokenizer.decode(ids[prefix:],skip_special_tokens=False)
                if '<|im_end|>' not in text or json.dumps(row['target'],ensure_ascii=False,separators=(',',':')) not in text:
                    raise ValueError('answer/ending target missing')
                visual=int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2)
                if len(ids)>p['max_context_tokens']:raise ValueError('context budget exceeded')
                prepared_visual=visual
                target_ids=ids[prefix:].tolist()
                if row['active']:batch=batch.to(model.device)
                value=backward_slot(model,batch,row['active'],p['gradient_accumulation'])
                if not row['active']:count=0;target_ids=[];visual=0
                loss_sum+=value
                step=i//p['gradient_accumulation'];stepped=i%p['gradient_accumulation']==0
                learning_rate=None;grad_norm=None
                if stepped:
                    learning_rate=p['learning_rate']*lr_factor(step,total_steps,p['warmup_steps'])
                    for opt in optimizer.param_groups:opt['lr']=learning_rate
                    grad_norm=float(torch.nn.utils.clip_grad_norm_(list(named.values()),p['clip_norm'],error_if_nonfinite=True))
                    optimizer.step();optimizer.zero_grad(set_to_none=True)
                    nonzero+=int(learning_rate>0)
                    nonzero_grad+=int(grad_norm>0)
                    effective+=int(learning_rate>0 and grad_norm>0)
                tokens+=count;inputs+=prefix;visuals+=visual
                record=dict(micro_step=i,question_id=row['question_id'],pair_id=row['pair_id'],
                    task=row['task'],call=row['call'],active=row['active'],weight=row['weight'],loss=value,weighted_loss=value*row['weight'],
                    prefix_tokens=prefix,input_tokens=len(ids),model_input_tokens=len(ids) if row['active'] else 0,prepared_visual_tokens=prepared_visual,visual_tokens=visual,supervised_tokens=count,
                    supervised_token_ids=target_ids,supervised_text=text if row['active'] else '',candidate_target_text=text,zero_contribution=not row['active'],optimizer_step=step,
                    optimizer_updated=stepped,learning_rate=learning_rate,gradient_norm=grad_norm,
                    seconds=time.perf_counter()-started)
                stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
                if stepped:
                    write_json(output/'status.json',dict(status='training',**record));print(json.dumps(record,ensure_ascii=False),flush=True)
        torch.cuda.synchronize();training_seconds=time.perf_counter()-started
        final_hash=parameter_hash()
        delta=sum(float((v.detach().float().cpu()-initial[n]).abs().sum()) for n,v in named.items())
        if final_hash==initial_hash or not math.isfinite(delta) or delta<=0:
            raise RuntimeError('no real LoRA update')
        model.save_pretrained(output/'adapter');processor.save_pretrained(output/'adapter')
        adapter={str(f.relative_to(output)):sha256(f) for f in sorted((output/'adapter').glob('*')) if f.is_file()}
        summary=dict(status='smoke_complete' if args.smoke else 'training_complete',group=args.arm,
            micro_steps=len(rows),optimizer_steps=len(rows)//p['gradient_accumulation'],
            nonzero_lr_updates=nonzero,nonzero_gradient_updates=nonzero_grad,effective_updates=effective,active_records=sum(r["active"] for r in rows),supervised_tokens=tokens,input_tokens=inputs,visual_tokens=visuals,
            training_seconds=training_seconds,mean_loss=loss_sum/len(rows),peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            initial_trainable_sha256=initial_hash,final_trainable_sha256=final_hash,parameter_l1_change=delta,
            adapter_sha256=adapter,examples_sha256=sha256(output/'examples.jsonl'),
            steps_sha256=sha256(output/'steps.jsonl'),evidence_verified=False)
        write_json(output/'training.json',summary);write_json(output/'status.json',summary)
        return verify(output)
    except BaseException as exc:
        write_json(output/'status.json',dict(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc)))
        raise


def verify(output):
    """Independently check step schedule, target logs and serialized final weights."""
    from safetensors import safe_open
    out=Path(output);s=json.loads((out/'training.json').read_text())
    c=json.loads((out/'config.json').read_text());p=c['protocol']
    rows=read_jsonl(out/'examples.jsonl');steps=read_jsonl(out/'steps.jsonl')
    if not c['smoke']:validate(rows)
    if len(rows)!=len(steps) or len(rows)!=(8 if c['smoke'] else 2560):raise ValueError('incomplete training')
    for name in ('examples','steps'):
        if sha256(out/(name+'.jsonl'))!=s[name+'_sha256']:raise ValueError('raw changed')
    nonzero=0;contribution={}
    for i,(r,t) in enumerate(zip(rows,steps),1):
        if (t['micro_step'],t['question_id'],t['task'],t['weight'])!=(i,r['question_id'],r['task'],r['weight']):raise ValueError('step identity mismatch')
        if t['active']!=r['active']:raise ValueError('effective mask changed')
        if t['optimizer_updated']!=(i%8==0) or t['optimizer_step']!=i//8:raise ValueError('step count')
        if i%8==0:
            lr=p['learning_rate']*lr_factor(i//8,320,8)
            if t['learning_rate']!=lr:raise ValueError('schedule mismatch')
            nonzero+=int(lr>0)
        if abs(t['weighted_loss']-t['loss']*r['weight'])>1e-8:raise ValueError('incorrect weighted loss')
        key='tool_answer' if r['task']=='tool_answer' else ('call' if r['call'] else 'direct')
        contribution[key]=contribution.get(key,0)+t['weighted_loss']/8
        if t['supervised_tokens']!=len(t['supervised_token_ids']):raise ValueError('token count')
        if r['active'] and '<|im_end|>' not in t['supervised_text']:raise ValueError('ending missing')
        if not r['active'] and (t['loss']!=0 or t['supervised_tokens']!=0 or t['supervised_token_ids']):raise ValueError('inactive contribution')
    for key,value in dict(nonzero_lr_updates=nonzero,micro_steps=len(rows),optimizer_steps=len(rows)//8,
        supervised_tokens=sum(t['supervised_tokens'] for t in steps),input_tokens=sum(t['prefix_tokens'] for t in steps),
        visual_tokens=sum(t['visual_tokens'] for t in steps)).items():
        if s[key]!=value:raise ValueError('summary mismatch '+key)
    for name,digest in s['adapter_sha256'].items():
        if sha256(out/name)!=digest:raise ValueError('saved adapter changed')
    init=json.loads((out/'initialization.json').read_text())
    if not init['initialized_from_adapter'] or init['initial_trainable_sha256']!=p['initial_trainable_sha256']:raise ValueError('wrong initial weights')
    h=hashlib.sha256()
    with safe_open(out/'adapter/adapter_model.safetensors',framework='pt',device='cpu') as f:
        stored={k.replace('.lora_A.weight','.lora_A.default.weight').replace('.lora_B.weight','.lora_B.default.weight'):f.get_tensor(k) for k in f.keys()}
    for name in init['trainable_parameter_order']:
        h.update(name.encode());h.update(stored.pop(name).float().numpy().tobytes())
    if stored or h.hexdigest()!=s['final_trainable_sha256'] or s['parameter_l1_change']<=0:raise ValueError('saved weights mismatch')
    result=dict(status='passed',saved_weights_verified=True,actual_V640_initialization=True,
        micro_steps=len(rows),optimizer_steps=len(rows)//8,nonzero_lr_updates=nonzero,
        loss_contribution=contribution,max_input_tokens=max(t['input_tokens'] for t in steps),evidence_verified=False)
    write_json(out/'verification.json',result)
    return result


def reload_check(args):
    """Load saved smoke adapter, check tensors and generate all smoke histories."""
    from .pipeline_v1 import load_policy, available_gpu
    from .pipeline_training import named_hash
    out=Path(args.output);p=protocol()
    if (out/'reload.json').exists():raise FileExistsError('reload evidence exists')
    write_json(out/'reload_gpu.json',claim_gpu(args.gpu or available_gpu()))
    model=load_policy(p,str(out/'adapter'))
    expected=json.loads((out/'training.json').read_text())
    actual=named_hash({n:v for n,v in model.model.named_parameters() if 'lora_' in n})
    if actual!=expected['final_trainable_sha256']:raise ValueError('reload tensor mismatch')
    records=[]
    for r in read_jsonl(out/'examples.jsonl'):
        raw=model.generate(r['history'],256)
        records.append(dict(question_id=r['question_id'],task=r['task'],active=r['active'],raw=raw))
    write_jsonl(out/'reload_raw.jsonl',records)
    result=dict(status='passed',loaded_lora_sha256=actual,records=len(records),
        raw_sha256=sha256(out/'reload_raw.jsonl'),evidence_verified=False)
    write_json(out/'reload.json',result)
    return result
