"""Warm-start trajectory SFT and an optimizer-step-matched direct SFT control.

Usage: python -m mirrorframe.trajectory_training prepare|verify|train --variant
policy|control [--smoke]. Complete real main-train tools and C0/ST teachers are
required. Outputs frozen supervision/protocol and separate immutable adapters.
No calibration/dev example enters either optimizer. Budgets match steps and
upper bounds; measured tokens/time are reported, not claimed compute-identical.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

from .io import read_jsonl,write_jsonl,write_json,sha256
from .trajectory_tools import ROOT,MAIN,RESERVE,train_rows,verify as verify_tools
from .trajectory_dialogue import training_examples,masked_batch
from .trajectory_policy import single_history
from .assisted_sft import example
from .input_variants import parse
from .expansion_diagnostic import run_id
from .overlay_diagnostic import free_gpus
from .provenance import snapshot


def source_hashes():
    names=('trajectory_training','trajectory_dialogue','trajectory_policy','assisted_sft',
           'input_variants','model','io','provenance')
    return {name:sha256(Path(__file__).with_name(name+'.py')) for name in names}


def completed_records(index_name,filename,digest_key,items):
    index=json.loads((ROOT/index_name).read_text())
    if index['status']!='complete':raise ValueError('completed run required: '+index_name)
    path=Path(index['path'])/filename
    if sha256(path)!=index[digest_key]:raise ValueError('raw changed: '+str(path))
    rows=read_jsonl(path);records={r['sample_id']:r for r in rows}
    if len(rows)!=len(items) or set(records)!=set(items):raise ValueError('raw coverage mismatch')
    return records,dict(path=str(path),sha256=sha256(path))


def prepare():
    protocol_path=ROOT/'training_protocol.json'
    if protocol_path.exists():raise FileExistsError('preserve frozen training')
    verify_tools()
    from .input_search import verify as verify_parent
    parent=verify_parent()
    teacher=json.loads((ROOT/'teacher_protocol.json').read_text())
    if sha256(Path(__file__).with_name('trajectory_teacher.py'))!=teacher['runner_sha256']:
        raise ValueError('teacher code changed')
    items={r['sample_id']:r for r in json.loads((ROOT/'train_inputs.json').read_text())}
    gold=train_rows(read_jsonl(MAIN),read_jsonl(RESERVE))
    tools,tool_identity=completed_records('tools_execution.json','tools.jsonl','tools_sha256',items)
    predictions={};identities={}
    for group in ('C0','ST'):
        predictions[group],identities[group]=completed_records('teacher_'+group+'_execution.json','raw.jsonl','raw_sha256',items)
        config=json.loads((Path(identities[group]['path']).parent/'config.json').read_text())
        if config['protocol_sha256']!=sha256(ROOT/'teacher_protocol.json') or config['group']!=group:
            raise ValueError('teacher run protocol mismatch')
        for sid,row in predictions[group].items():
            if row['group']!=group or parse(row['raw']['text'],group)!=(row['semantic_answer'],row['reason']):
                raise ValueError('teacher parsing differs')
            expected=items[sid]['image_sha256'] if group=='C0' else tools[sid]['view_sha256']
            if row['image_sha256']!=expected:raise ValueError('teacher image mismatch')
    config=json.loads((Path(tool_identity['path']).parent/'config.json').read_text())
    if config['protocol_sha256']!=sha256(ROOT/'tool_protocol.json'):
        raise ValueError('tool run protocol mismatch')
    datasets=dict(policy=[],control=[]);actions=Counter()
    for row in gold:
        sid=row['sample_id'];item=items[sid];tool=tools[sid]
        if sha256(tool['view_path'])!=tool['view_sha256'] or tool['image_sha256']!=item['image_sha256']:
            raise ValueError('tool image mismatch')
        examples=training_examples(row,item,tool,predictions['C0'][sid]['raw']['text'],predictions['ST'][sid]['raw']['text'])
        actions[examples[0]['target']['action']]+=1
        for e in examples:
            datasets['policy'].append(dict(sample_id=sid,source_group=row['source_group'],split='train',
                label_origin='machine_assisted_counterfactual_and_reviewed_state',evidence_verified=False,**e))
        for task in ('answer','state'):
            prompt,target=example(row,task)
            datasets['control'].append(dict(sample_id=sid,source_group=row['source_group'],split='train',
                label_origin=row['label_origin'],evidence_verified=False,task=task,
                history=single_history(dict(image=item['image'],prompt=prompt)),target=target))
    if not actions['locate']:
        raise ValueError('no positive train action examples; do not claim a learned tool policy')
    files={}
    for variant,rows in datasets.items():
        if len(rows)!=1280:raise ValueError('expected1280 supervised turns')
        random.Random(20260920).shuffle(rows)
        path=ROOT/('train_'+variant+'.jsonl');write_jsonl(path,rows);files[str(path)]=sha256(path)
    p=dict(name='trajectory_sft_v1_training',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256=source_hashes(),
        train_sha256=files,tools=tool_identity,teachers=identities,actions=dict(actions),
        teacher_protocol_sha256=sha256(ROOT/'teacher_protocol.json'),
        model=parent['model'],initial_adapter=str(Path(parent['training_run'])/'adapter'),
        initial_adapter_sha256=parent['adapter_sha256'],parent_protocol_sha256=sha256('artifacts/input_search_v1/protocol.json'),
        seed=20260920,epochs=1,micro_batch=1,gradient_accumulation=8,optimizer_steps=160,
        learning_rate=5e-5,warmup_steps=8,weight_decay=.01,clip_norm=1.,max_pixels_per_image=262144,
        max_images_per_example=2,lora_rank=8,lora_alpha=16,vision_frozen=True,
        variants=['policy','control'],evidence_verified=False,resume_supported=False,
        control='Same initial adapter,640train questions,1280 assistant turns,160optimizer steps,optimizer/hyperparameters and image upper bounds; control repeats original-image answer/state SFT. Actual supervised/input/visual tokens and GPU time differ and must be reported.',
        smoke='First8shuffled turns,1optimizer step,disposable adapter. Full variants always warm-start original saved adapter, never smoke.')
    write_json(protocol_path,p)
    return p


def verify():
    p=json.loads((ROOT/'training_protocol.json').read_text())
    verify_tools()
    if p['source_sha256']!=source_hashes():raise ValueError('frozen training code changed')
    for path,digest in p['train_sha256'].items():
        if sha256(path)!=digest:raise ValueError('supervision changed')
    for identity in [p['tools'],*p['teachers'].values()]:
        if sha256(identity['path'])!=identity['sha256']:raise ValueError('training source changed')
    if sha256(ROOT/'teacher_protocol.json')!=p['teacher_protocol_sha256']:
        raise ValueError('teacher protocol changed')
    if sha256('artifacts/input_search_v1/protocol.json')!=p['parent_protocol_sha256']:
        raise ValueError('parent protocol changed')
    for name,digest in p['initial_adapter_sha256'].items():
        if sha256(Path(p['initial_adapter']).parent/name)!=digest:raise ValueError('warm-start adapter changed')
    return p


def train(variant,smoke=False):
    p=verify();suffix=variant+('_smoke' if smoke else '')
    index=ROOT/('training_'+suffix+'_execution.json')
    if index.exists():raise FileExistsError('preserve prior training run')
    # Do not start a second task GPU job while another variant is active.
    for file in ROOT.glob('training_*_execution.json'):
        other=json.loads(file.read_text())
        if other['status'] not in ('complete','failed'):
            raise ValueError('resolve existing training process before starting another')
    output=Path('artifacts/runs')/run_id('trajectory_sft_'+suffix);output.mkdir(parents=True)
    identity=dict(path=str(output),pid=os.getpid(),variant=variant,smoke=smoke)
    write_json(index,dict(identity,status='starting'))
    try:
        began=time.monotonic()
        while True:
            available,raw=free_gpus()
            if available:break
            if time.monotonic()-began>=60:raise RuntimeError('GPU unavailable within60s; waiter exits')
            time.sleep(min(10,max(0,60-(time.monotonic()-began))))
        gpu,uuid=available[0];os.environ['CUDA_VISIBLE_DEVICES']=uuid
        write_json(output/'gpu.json',dict(index=gpu,uuid=uuid,before_load=raw))
        write_json(output/'config.json',dict(identity,protocol_sha256=sha256(ROOT/'training_protocol.json'),
            protocol=p,provenance=snapshot(output,p['model'])))
        import torch
        from transformers import AutoProcessor,AutoModelForImageTextToText,set_seed
        from peft import PeftModel
        set_seed(p['seed']);torch.set_num_threads(4)
        processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
        processor.image_processor.max_pixels=p['max_pixels_per_image']
        processor.image_processor.size['longest_edge']=p['max_pixels_per_image']
        base=AutoModelForImageTextToText.from_pretrained(p['model'],local_files_only=True,
            dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        model=PeftModel.from_pretrained(base,p['initial_adapter'],is_trainable=True)
        model.config.use_cache=False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads();model.train()
        if any(param.requires_grad for name,param in model.named_parameters() if 'visual' in name):
            raise ValueError('vision encoder must remain frozen')
        params=[param for param in model.parameters() if param.requires_grad]
        if not params:raise ValueError('empty trainable adapter')
        initial=[param.detach().cpu().clone() for param in params]
        optimizer=torch.optim.AdamW(params,lr=p['learning_rate'],weight_decay=p['weight_decay'])
        optimizer.zero_grad(set_to_none=True)
        rows=read_jsonl(ROOT/('train_'+variant+'.jsonl'))
        if smoke:rows=rows[:8]
        accumulation=p['gradient_accumulation'];tokens=0;inputs=0;visuals=0;losses=[]
        started=time.perf_counter()
        with (output/'steps.jsonl').open('x') as stream:
            for i,row in enumerate(rows):
                if row['split']!='train':raise ValueError('nontrain optimizer example')
                images=sum(part.get('type')=='image' for turn in row['history'] if isinstance(turn['content'],list) for part in turn['content'])
                if images>p['max_images_per_example']:raise ValueError('image budget exceeded')
                batch,mask=masked_batch(processor,row['history'],row['target']);batch=batch.to(model.device)
                loss=model(**batch).loss
                if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                (loss/accumulation).backward();losses.append(float(loss.detach()))
                count=mask['supervised_tokens'];tokens+=count
                input_count=int(batch['input_ids'].shape[1]);inputs+=input_count
                visual_count=int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2);visuals+=visual_count
                stepped=(i+1)%accumulation==0
                if stepped:
                    step=(i+1)//accumulation
                    factor=min(step/p['warmup_steps'],max(0,(p['optimizer_steps']-step)/(p['optimizer_steps']-p['warmup_steps'])))
                    for group in optimizer.param_groups:group['lr']=p['learning_rate']*factor
                    torch.nn.utils.clip_grad_norm_(params,p['clip_norm'],error_if_nonfinite=True)
                    optimizer.step();optimizer.zero_grad(set_to_none=True)
                record=dict(micro_step=i+1,sample_id=row['sample_id'],task=row['task'],loss=losses[-1],
                    supervised_tokens=count,input_tokens=input_count,visual_tokens=visual_count,
                    optimizer_step=(i+1)//accumulation,seconds=time.perf_counter()-started)
                stream.write(json.dumps(record)+'\n');stream.flush()
                if stepped:
                    write_json(output/'status.json',dict(status='training',**record));print(json.dumps(record),flush=True)
        if len(rows)%accumulation:raise ValueError('incomplete accumulation window')
        delta=sum(float((param.detach().cpu()-before).abs().sum()) for param,before in zip(params,initial))
        if not math.isfinite(delta) or delta<=0:raise ValueError('adapter did not change')
        model.save_pretrained(output/'adapter');processor.save_pretrained(output/'adapter')
        adapter={str(file.relative_to(output)):sha256(file) for file in sorted((output/'adapter').glob('*')) if file.is_file()}
        result=dict(identity,status='complete',micro_steps=len(rows),optimizer_steps=len(rows)//accumulation,
            supervised_tokens=tokens,input_tokens=inputs,visual_tokens=visuals,seconds=time.perf_counter()-started,
            mean_loss=sum(losses)/len(losses),parameter_l1_change=delta,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),trainable_parameters=sum(param.numel() for param in params),
            adapter_sha256=adapter,evidence_verified=False,evaluation_complete=False)
        write_json(output/'training.json',result);write_json(output/'status.json',result);write_json(index,result)
    except Exception as exc:
        result=dict(identity,status='failed',error=repr(exc))
        write_json(output/'status.json',result);write_json(index,result)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','verify','train'])
    parser.add_argument('--variant',choices=['policy','control'],default='policy')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.action=='train':train(args.variant,args.smoke)
    else:
        p=globals()[args.action]()
        print(json.dumps(dict(name=p['name'],actions=p['actions'])))
