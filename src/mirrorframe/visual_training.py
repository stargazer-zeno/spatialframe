"""Run the six frozen visual-assistance SFT groups from independent base LoRAs.

Usage: python -m mirrorframe.visual_training train|verify --group V320
  --dataset-dir <training directory> --protocol <protocol.json>
  --resource-root <checkout containing relative image paths> --output-dir <new run>
  --gpu <GPU UUID> [--smoke]. Verify needs only --output-dir.
Reads accepted-only manifests and actual pixels; writes immutable input/source
snapshots, assistant-only token records, final adapter, costs and update evidence.
Formal training never resumes a partial run or initializes from a prior adapter.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

from .io import read_jsonl, write_json, write_jsonl, sha256
from .visual_training_prep import GROUPS, require_formal
from .trajectory_dialogue import masked_batch


def lr_factor(step, total, warmup):
    """Match the frozen historical schedule, including its zero-LR last update."""
    if not 0 < warmup < total or not 1 <= step <= total:
        raise ValueError('invalid optimizer schedule')
    return min(step / warmup, max(0., (total-step)/(total-warmup)))


def validate_rows(rows, group):
    """Fail closed on split, exposure, task and answer-only input violations."""
    definition = GROUPS[group]
    sources = 320 if definition['pool'] == 'old' else 640
    require_formal(rows, sources)
    expected = sources * 4 * definition['epochs']
    if len(rows) != expected:
        raise ValueError('sequence count differs from frozen exposure')
    seen = Counter()
    pairs = {}
    epochs = {}
    for row in rows:
        if definition['pool'] == 'old' and row['split'] != 'old_train':
            raise ValueError('old-only group contains new source')
        if row['target']['semantic_answer'] not in ('left', 'right', 'unknown'):
            raise ValueError('invalid answer label')
        if row['epoch'] not in range(definition['epochs']) or row['task'] not in (0,1):
            raise ValueError('invalid epoch/task')
        if row['variant'] != ('C0' if row['task'] == 0 else definition['variant']):
            raise ValueError('representation differs from frozen group')
        history = row['history']
        if len(history) != 1 or history[0]['role'] != 'user':
            raise ValueError('only one original user turn allowed')
        content = history[0]['content']
        if (len(content) != 2 or content[0].get('type') != 'image'
                or content[1].get('type') != 'text'
                or set(content[0]) != {'type','image'}
                or set(content[1]) != {'type','text'}):
            raise ValueError('model input must contain one image and one question prompt')
        if row['question'] not in content[1]['text']:
            raise ValueError('question missing from prompt')
        key = (row['question_id'], row['epoch'], row['task'])
        seen[key] += 1
        pairs.setdefault(row['pair_id'],set()).add(row['question_id'])
        epochs.setdefault(row['epoch'],[]).append((row['question_id'],row['task']))
    if any(n != 1 for n in seen.values()) or any(len(v) != 2 for v in pairs.values()):
        raise ValueError('duplicate example or incomplete body/screen pair')
    if len(seen) != expected or len({r['question_id'] for r in rows}) != sources*2:
        raise ValueError('question exposure differs')
    if definition['epochs'] == 2 and epochs[0] != epochs[1]:
        raise ValueError('repeat group must preserve exact first-epoch order')
    return len(rows) // 8


def load_inputs(dataset_dir, protocol_path, group, resource_root):
    dataset_dir, protocol_path = Path(dataset_dir).resolve(), Path(protocol_path).resolve()
    root = Path(resource_root).resolve()
    protocol = json.loads(protocol_path.read_text())
    manifest_path = dataset_dir/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    source = dataset_dir/(group+'_accepted_only.jsonl')
    if manifest['protocol_sha256'] != sha256(protocol_path):
        raise ValueError('training protocol hash mismatch')
    if manifest['artifacts'].get(source.name) != sha256(source):
        raise ValueError('accepted dataset hash mismatch')
    if not manifest['groups'][group]['formal_ready']:
        raise ValueError('group has pending sources')
    if (protocol['initial_adapter'] is not None
            or protocol['independent_lora_initialization'] is not True
            or protocol['groups'] != GROUPS or protocol['micro_batch'] != 1
            or protocol['gradient_accumulation'] != 8):
        raise ValueError('frozen initialization/exposure differs')
    rows = read_jsonl(source)
    steps = validate_rows(rows, group)
    image_map = {}
    for row in rows:
        name = row['history'][0]['content'][0]['image']
        path = Path(name)
        path = path.resolve() if path.is_absolute() else (root/path).resolve()
        if name in image_map:
            if image_map[name]['sha256'] != row['image_sha256']:
                raise ValueError('inconsistent image identity')
        else:
            digest = sha256(path)
            if digest != row['image_sha256']:
                raise ValueError('pixels changed: '+str(path))
            image_map[name] = dict(path=str(path), sha256=digest)
        row['history'][0]['content'][0]['image'] = str(path)
    metadata = Path(protocol['model'])/'.spatialframe-download.json'
    if json.loads(metadata.read_text()) != protocol['model_download']:
        raise ValueError('pinned base model manifest changed')
    return protocol, rows, dict(dataset_path=str(source), dataset_sha256=sha256(source),
        manifest_path=str(manifest_path), manifest_sha256=sha256(manifest_path),
        protocol_path=str(protocol_path), protocol_sha256=sha256(protocol_path),
        resource_root=str(root), images=image_map, optimizer_steps=steps)


def claim_gpu(uuid):
    """Check the assigned UUID immediately before loading; never switch devices."""
    if not uuid or not uuid.startswith('GPU-'):
        raise ValueError('explicit GPU UUID required')
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'],text=True)
    rows = [line.strip().split(', ') for line in raw.strip().splitlines()]
    target = [r for r in rows if r[0] == uuid]
    if len(target) != 1 or int(target[0][1]) >= 1000 or int(target[0][2]) >= 10:
        raise RuntimeError('assigned GPU unavailable; no waiter left running')
    processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory',
        '--format=csv,noheader,nounits'],text=True)
    if any(line.strip().startswith(uuid+',') for line in processes.splitlines()):
        raise RuntimeError('assigned GPU already has a compute process')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    return dict(uuid=uuid,before_load=raw,compute_before_load=processes)


def train(args):
    p, rows, identity = load_inputs(args.dataset_dir,args.protocol,args.group,args.resource_root)
    total_steps = identity['optimizer_steps']
    rows = rows[:8] if args.smoke else rows
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'status.json',dict(status='starting',host=os.uname().nodename,pid=os.getpid()))
    try:
        write_json(output/'gpu.json',claim_gpu(args.gpu))
        from .provenance import snapshot
        provenance = snapshot(output,p['model'])
        write_json(output/'config.json',dict(protocol=p,group=args.group,smoke=args.smoke,
            input_identity=identity,provenance=provenance,source_commit=subprocess.check_output(
                ['git','rev-parse','HEAD'],text=True).strip(),host=os.uname().nodename,pid=os.getpid(),
            command=list(__import__('sys').argv),resume_supported=False))
        write_jsonl(output/'examples.jsonl',rows)
        import torch
        from peft import LoraConfig,get_peft_model
        from transformers import AutoModelForImageTextToText,AutoProcessor,set_seed
        set_seed(p['seed']);torch.set_num_threads(4)
        processor = AutoProcessor.from_pretrained(p['model'],local_files_only=True)
        processor.image_processor.max_pixels = p['max_pixels']
        processor.image_processor.size['longest_edge'] = p['max_pixels']
        model = AutoModelForImageTextToText.from_pretrained(p['model'],local_files_only=True,
            dtype=torch.bfloat16,device_map={'':0},attn_implementation=p['attention'])
        targets = [n for n,m in model.named_modules() if 'language_model' in n
            and n.rsplit('.',1)[-1] in p['lora_target_leaf_names'] and isinstance(m,torch.nn.Linear)]
        if not targets:raise ValueError('no actual LoRA targets')
        model = get_peft_model(model,LoraConfig(r=p['lora_rank'],lora_alpha=p['lora_alpha'],
            lora_dropout=p['lora_dropout'],bias=p['lora_bias'],target_modules=targets,task_type='CAUSAL_LM'))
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
        write_json(output/'initialization.json',dict(base=p['model'],base_revision=p['model_download']['resolved_revision'],
            seed=p['seed'],initialized_from_adapter=False,initial_trainable_sha256=initial_hash,
            trainable_parameters=sum(v.numel() for v in named.values()),lora_targets=targets,
            trainable_parameter_order=list(named)))
        optimizer = torch.optim.AdamW(named.values(),lr=p['learning_rate'],weight_decay=p['weight_decay'],
            betas=tuple(p['betas']),eps=p['eps'],amsgrad=p['amsgrad'])
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        started=time.perf_counter();tokens=inputs=visuals=nonzero=0;loss_sum=0.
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
                batch=batch.to(model.device);loss=model(**batch).loss
                if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                (loss/p['gradient_accumulation']).backward()
                value=float(loss.detach());loss_sum+=value
                step=i//p['gradient_accumulation'];stepped=i%p['gradient_accumulation']==0
                learning_rate=None;grad_norm=None
                if stepped:
                    learning_rate=p['learning_rate']*lr_factor(step,total_steps,p['warmup_steps'])
                    for opt in optimizer.param_groups:opt['lr']=learning_rate
                    grad_norm=float(torch.nn.utils.clip_grad_norm_(list(named.values()),p['clip_norm'],error_if_nonfinite=True))
                    optimizer.step();optimizer.zero_grad(set_to_none=True)
                    nonzero+=int(learning_rate>0)
                tokens+=count;inputs+=prefix;visuals+=visual
                record=dict(micro_step=i,question_id=row['question_id'],pair_id=row['pair_id'],
                    epoch=row['epoch'],task=row['task'],variant=row['variant'],loss=value,
                    prefix_tokens=prefix,input_tokens=len(ids),visual_tokens=visual,supervised_tokens=count,
                    supervised_token_ids=ids[prefix:].tolist(),supervised_text=text,optimizer_step=step,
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
        summary=dict(status='smoke_complete' if args.smoke else 'training_complete',group=args.group,
            micro_steps=len(rows),optimizer_steps=len(rows)//p['gradient_accumulation'],
            nonzero_lr_updates=nonzero,supervised_tokens=tokens,input_tokens=inputs,visual_tokens=visuals,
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
    """Recompute integer counts and saved-adapter identity from actual raw logs."""
    output=Path(output);summary=json.loads((output/'training.json').read_text())
    config=json.loads((output/'config.json').read_text());p=config['protocol'];group=config['group']
    rows=read_jsonl(output/'examples.jsonl');steps=read_jsonl(output/'steps.jsonl')
    if summary['examples_sha256']!=sha256(output/'examples.jsonl') or summary['steps_sha256']!=sha256(output/'steps.jsonl'):
        raise ValueError('raw changed')
    if len(rows)!=len(steps) or summary['micro_steps']!=len(rows):raise ValueError('incomplete raw')
    if not config['smoke']:validate_rows(rows,group)
    elif len(rows)!=8:raise ValueError('smoke must have exactly one accumulation batch')
    total=1280//8 if group=='V320' else 2560//8
    nonzero=tokens=inputs=visuals=0
    for i,(row,step) in enumerate(zip(rows,steps),1):
        for key in ('question_id','pair_id','epoch','task','variant'):
            if row[key]!=step[key]:raise ValueError('raw order differs')
        updated=i%8==0
        if step['micro_step']!=i or step['optimizer_step']!=i//8 or step['optimizer_updated']!=updated:
            raise ValueError('wrong optimizer count')
        if updated:
            expected=p['learning_rate']*lr_factor(i//8,total,p['warmup_steps'])
            if step['learning_rate']!=expected:raise ValueError('wrong LR')
            nonzero+=int(expected>0)
        if step['supervised_tokens']!=len(step['supervised_token_ids']) or step['supervised_tokens']<=0:
            raise ValueError('missing actual target tokens')
        tokens+=step['supervised_tokens'];inputs+=step['prefix_tokens'];visuals+=step['visual_tokens']
    for key,value in dict(supervised_tokens=tokens,input_tokens=inputs,visual_tokens=visuals,
                          nonzero_lr_updates=nonzero,optimizer_steps=len(rows)//8).items():
        if summary[key]!=value:raise ValueError('summary count differs: '+key)
    if summary['initial_trainable_sha256']==summary['final_trainable_sha256'] or summary['parameter_l1_change']<=0:
        raise ValueError('weight update not demonstrated')
    for path,digest in summary['adapter_sha256'].items():
        if sha256(output/path)!=digest:raise ValueError('adapter changed')
    from safetensors import safe_open
    h=hashlib.sha256()
    # Adapter serialization drops the default adapter name. Restore that suffix
    # to independently compare saved tensors with the in-memory final digest.
    with safe_open(output/'adapter/adapter_model.safetensors',framework='pt',device='cpu') as f:
        stored={k.replace('.lora_A.weight','.lora_A.default.weight').replace(
            '.lora_B.weight','.lora_B.default.weight'):f.get_tensor(k) for k in f.keys()}
    initialization=json.loads((output/'initialization.json').read_text())
    # Record the exact named_parameters order rather than assume tensor-file order.
    for name in initialization['trainable_parameter_order']:
        h.update(name.encode());h.update(stored.pop(name).float().numpy().tobytes())
    if stored or h.hexdigest()!=summary['final_trainable_sha256']:
        raise ValueError('saved LoRA weights do not match final model')
    audit=dict(status='passed',group=group,micro_steps=len(rows),optimizer_steps=len(rows)//8,
        nonzero_lr_updates=nonzero,actual_saved_weights_verified=True,evidence_verified=False)
    write_json(output/'verification.json',audit)
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['train','verify'])
    parser.add_argument('--group',choices=list(GROUPS))
    parser.add_argument('--dataset-dir');parser.add_argument('--protocol')
    parser.add_argument('--resource-root',default='.')
    parser.add_argument('--output-dir',required=True);parser.add_argument('--gpu')
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.action=='train':
        if not all((args.group,args.dataset_dir,args.protocol,args.gpu)):
            parser.error('train requires --group --dataset-dir --protocol --gpu')
        result=train(args)
    else:result=verify(args.output_dir)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
