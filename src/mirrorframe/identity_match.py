"""Train and evaluate the original-image identity-information/repeated-answer matched comparison.

Usage: python -m mirrorframe.identity_match prepare|verify|train|evaluate.
Reads accepted main/reserve annotations and pinned base weights; writes frozen
train-only supervision, independent LoRA runs and original-image raw evaluation.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

from .assisted_sft import example
from .expansion_diagnostic import prompt, run_id
from .io import read_jsonl, write_jsonl, write_json, sha256, safe_image
from .paired_diagnostic import parse

ROOT = Path('artifacts/identity_match_v1')
ORIGINAL = Path('/root/nas/spatialframe')
MAIN = Path('data/annotations/assisted_reviewed_v3/pairs.jsonl')
RESERVE = MAIN.with_name('reserve_pairs.jsonl')
GPU = 'GPU-d1dfbcd1-99f5-e9ba-f62f-b2b50e596c95'
SEED = 20260920
STATE_PREFIX = ('Inspect the current image and question. Return only JSON with state containing '
    'frame (body or screen), target_box and owner_box ([xmin,ymin,xmax,ymax] in original '
    'image pixels)')
STATE_SUFFIX = ('. Also return semantic_answer (left, right or unknown) for the current question. '
    'Do not equate anatomical identity with screen side. Do not use Markdown.\nQuestion: ')


def supervision(row, group, slot):
    """Use identical inputs/structure; only the auxiliary target value differs."""
    answer_prompt, answer = example(row, 'answer')
    if group not in ('M_ID', 'M_REP') or slot not in (0, 1):
        raise ValueError('invalid group/slot')
    if slot == 0:
        return answer_prompt, answer, 'answer'
    state = {k: row[k] for k in ('frame', 'target_box', 'owner_box')}
    state['auxiliary_side'] = row['body_identity'] if group == 'M_ID' else row['semantic_answer']
    if state['auxiliary_side'] not in ('left', 'right'):
        raise ValueError('missing accepted auxiliary label')
    instruction = STATE_PREFIX + ', and auxiliary_side (an auxiliary left or right label)'
    return instruction + STATE_SUFFIX + row['question'], dict(state=state, **answer), 'state'


def partition():
    main, reserve = read_jsonl(MAIN), read_jsonl(RESERVE)
    sets = dict(train=[r for r in main if r['split'] == 'train'],
        calibration=[r for r in reserve if r['split'] == 'train'],
        dev_old=[r for r in main if r['split'] == 'dev'],
        dev_new=[r for r in reserve if r['split'] == 'dev'])
    if {k:len(v) for k,v in sets.items()} != dict(train=640, calibration=106, dev_old=160, dev_new=40):
        raise ValueError('unexpected split sizes')
    source_sets = {k:{r['source_group'] for r in v} for k,v in sets.items()}
    for a in sets:
        for b in sets:
            if a != b and source_sets[a] & source_sets[b]:
                raise ValueError('source overlap')
    if len({r['sample_id'] for rows in sets.values() for r in rows}) != 946:
        raise ValueError('duplicate sample')
    return sets


def source_hashes():
    names = ('identity_match.py','assisted_sft.py','expansion_diagnostic.py','model.py','paired_diagnostic.py','io.py','provenance.py')
    return {n:sha256(Path(__file__).with_name(n)) for n in names}


def prepare():
    if ROOT.exists():
        raise FileExistsError('preserve frozen version')
    sets = partition()
    manifest = json.loads(MAIN.with_name('manifest.json').read_text())
    for p in (MAIN, RESERVE):
        if sha256(p) != manifest['artifact_sha256'][str(p)]:
            raise ValueError('accepted data changed')
    original_images = ORIGINAL/'data/mirrorqa_dedup_v1/images'
    from PIL import Image
    images = {}
    for row in [r for rows in sets.values() for r in rows]:
        path = safe_image(original_images, row['image'])
        if row['image'] not in images:
            with Image.open(path) as im:
                size=im.size; im.verify()
            images[row['image']] = dict(path=str(path), sha256=sha256(path), size=list(size))
    train_order = [(r, slot) for r in sorted(sets['train'],key=lambda r:r['sample_id']) for slot in (0,1)]
    random.Random(SEED).shuffle(train_order)
    ROOT.mkdir(parents=True)
    for group in ('M_ID','M_REP'):
        records=[]
        for row,slot in train_order:
            instruction,target,task=supervision(row,group,slot)
            item=images[row['image']]
            records.append(dict(sample_id=row['sample_id'],source_group=row['source_group'],split='train',
                slot=slot,task=task,view='original',image=item['path'],image_sha256=item['sha256'],
                prompt=instruction,target=target,label_origin=row['label_origin'],evidence_verified=False))
        write_jsonl(ROOT/f'train_{group}.jsonl',records)
    inputs=[]
    for split in ('calibration','dev_old','dev_new'):
        for row in sorted(sets[split],key=lambda r:r['sample_id']):
            item=images[row['image']];instruction=prompt(dict(question=row['question']),'C0')
            inputs.append(dict(sample_id=row['sample_id'],split=split,question=row['question'],image=item['path'],
                image_sha256=item['sha256'],prompt=instruction,prompt_sha256=hashlib.sha256(instruction.encode()).hexdigest()))
    write_jsonl(ROOT/'eval_inputs.jsonl',inputs)
    parent=json.loads((ORIGINAL/'artifacts/input_search_v1/protocol.json').read_text())
    from .provenance import snapshot
    provenance=snapshot(ROOT/'preparation',parent['model'])
    protocol=dict(name='identity_match_v1',frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256=source_hashes(),
        data_sha256={str(p):sha256(p) for p in (MAIN,RESERVE)},
        train_sha256={g:sha256(ROOT/f'train_{g}.jsonl') for g in ('M_ID','M_REP')},eval_sha256=sha256(ROOT/'eval_inputs.jsonl'),
        model=parent['model'],model_download=parent['model_download'],provenance=provenance,
        original_image_root=str(original_images),original_checkout=str(ORIGINAL),gpu_uuid=GPU,
        seed=SEED,epochs=1,micro_batch=1,gradient_accumulation=8,optimizer_steps=160,
        learning_rate=1e-4,warmup_steps=8,schedule='inherited min(step/8,(160-step)/152)',
        weight_decay=.01,adam_betas=[.9,.999],adam_eps=1e-8,gradient_clip=1.0,
        lora_rank=8,lora_alpha=16,lora_dropout=0,max_pixels=262144,max_new_tokens=256,
        gradient_checkpointing=True,dtype='bfloat16',train_records=1280,groups=['M_ID','M_REP'],
        independent_base_initialization=True,checkpoint_selection='final only',resume_supported=False,
        supervision=dict(M_ID='answer + common state with auxiliary_side=body_identity',M_REP='answer + same state with auxiliary_side=semantic_answer'),
        scope='Single-seed historically exposed development. Same inputs, target structure and token lengths; only auxiliary supervision values differ. This does not alone establish structural binding or equal runtime.',
        user_authorization='Use existing data; no new sources, no manual review prerequisite, no tool dependence.',evidence_verified=False)
    write_json(ROOT/'protocol.json',protocol)
    freeze_matching_checks(protocol)
    return verify()


def verify():
    p=json.loads((ROOT/'protocol.json').read_text())
    if sha256(ROOT/'matching.json') != p['matching_sha256']: raise ValueError('matching check changed')
    matching=json.loads((ROOT/'matching.json').read_text())
    for name in ('matched_tokens','subsets'):
        if sha256(ROOT/(name+'.jsonl'))!=matching[name+'_sha256']:raise ValueError('frozen matching artifact changed')
    if p['source_sha256'] != source_hashes(): raise ValueError('frozen runner changed')
    partition()
    for path,digest in p['data_sha256'].items():
        if sha256(path)!=digest: raise ValueError('data changed')
    for g,digest in p['train_sha256'].items():
        if sha256(ROOT/f'train_{g}.jsonl')!=digest: raise ValueError('train changed')
    if sha256(ROOT/'eval_inputs.jsonl')!=p['eval_sha256']: raise ValueError('evaluation inputs changed')
    seen={}
    for row in read_jsonl(ROOT/'train_M_ID.jsonl')+read_jsonl(ROOT/'eval_inputs.jsonl'):
        seen[row['image']]=row['image_sha256']
    for path,digest in seen.items():
        if sha256(path)!=digest: raise ValueError('pixels changed')
    if json.loads((Path(p['model'])/'.spatialframe-download.json').read_text())!=p['model_download']:
        raise ValueError('model manifest changed')
    import importlib.metadata
    for name,version in p['provenance']['packages'].items():
        if version is not None and importlib.metadata.version(name)!=version: raise ValueError('dependency changed '+name)
    for f in p['provenance']['weight_files']:
        st=(Path(p['model'])/f['name']).stat()
        if st.st_size!=f['bytes'] or st.st_mtime_ns!=f['mtime_ns']: raise ValueError('weight metadata changed')
    return p


def claim_gpu():
    start=time.monotonic()
    while True:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        rows=[x.strip().split(', ') for x in raw.strip().splitlines()]
        target=[r for r in rows if r[1]==GPU]
        if len(target)!=1: raise RuntimeError('assigned GPU UUID missing')
        if int(target[0][2])<1000 and int(target[0][3])<10:
            os.environ['CUDA_VISIBLE_DEVICES']=GPU
            return dict(uuid=GPU,before_load=raw)
        if time.monotonic()-start>=60: raise RuntimeError('assigned GPU unavailable; no waiter')
        time.sleep(min(10,max(0,60-(time.monotonic()-start))))


def parameter_hash(model):
    digest=hashlib.sha256()
    for name,param in model.named_parameters():
        if param.requires_grad:
            digest.update(name.encode());digest.update(param.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def smoke_rows(rows):
    """Select eight fixed train tasks spanning both auxiliary values and relations."""
    selected=[]
    for task in ('state','answer'):
        for aux in ('left','right'):
            for same in (True,False):
                candidates=[r for r in rows if r['task']==task and r not in selected and
                    (r['target'].get('state',{}).get('auxiliary_side',r['target']['semantic_answer'])==aux) and
                    (task=='answer' or (r['target']['state']['auxiliary_side']==r['target']['semantic_answer'])==same)]
                if candidates: selected.append(candidates[0])
    selected += [r for r in rows if r not in selected][:8-len(selected)]
    return selected


def freeze_matching_checks(protocol):
    """Freeze paired templates, full chat token masks and label-defined subsets."""
    from transformers import AutoProcessor
    from PIL import Image
    import torch
    torch.set_num_threads(4)
    processor=AutoProcessor.from_pretrained(protocol['model'],local_files_only=True)
    processor.image_processor.max_pixels=protocol['max_pixels']
    processor.image_processor.size['longest_edge']=protocol['max_pixels']
    left=read_jsonl(ROOT/'train_M_ID.jsonl');right=read_jsonl(ROOT/'train_M_REP.jsonl')
    checks=[];changed=0
    for a,b in zip(left,right):
        if {k:v for k,v in a.items() if k!='target'} != {k:v for k,v in b.items() if k!='target'}:
            raise ValueError('non-target group difference')
        aa=json.loads(json.dumps(a['target']));bb=json.loads(json.dumps(b['target']))
        if a['task']=='state':
            aa['state'].pop('auxiliary_side');bb['state'].pop('auxiliary_side')
        if aa!=bb:raise ValueError('non-auxiliary target difference')
        changed += a['target']!=b['target']
        with Image.open(a['image']) as image: image=image.convert('RGB')
        user=dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=a['prompt'])])
        prefix=processor.apply_chat_template([user],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt')
        length=prefix['input_ids'].shape[1]; lengths=[];aux=[]
        for item in (a,b):
            reply=dict(role='assistant',content=[dict(type='text',text=json.dumps(item['target'],ensure_ascii=False))])
            batch=processor.apply_chat_template([user,reply],tokenize=True,add_generation_prompt=False,enable_thinking=False,return_dict=True,return_tensors='pt')
            if not torch.equal(batch['input_ids'][0,:length],prefix['input_ids'][0]):raise ValueError('template prefix mismatch')
            target=batch['input_ids'][0,length:]
            if processor.tokenizer.convert_tokens_to_ids('<|im_end|>') not in target:raise ValueError('missing end supervision')
            lengths.append(len(target));aux.append(len(processor.tokenizer.encode(item['target']['state']['auxiliary_side'],add_special_tokens=False)) if item['task']=='state' else 0)
        if lengths[0]!=lengths[1] or aux[0]!=aux[1]:raise ValueError('token matching failed')
        checks.append(dict(sample_id=a['sample_id'],slot=a['slot'],task=a['task'],input_tokens=length,supervised_tokens=lengths[0],auxiliary_tokens=aux[0],different=a['target']!=b['target']))
    sets=partition();subsets=[]
    for split,rows in sets.items():
        by_pair={r['pair_id']:r for r in rows if r['frame']=='screen'}
        for r in rows:
            screen=by_pair[r['pair_id']]
            subsets.append(dict(sample_id=r['sample_id'],pair_id=r['pair_id'],source_group=r['source_group'],split=split,
                relation='same' if screen['body_identity']==screen['semantic_answer'] else 'opposite'))
    write_jsonl(ROOT/'matched_tokens.jsonl',checks);write_jsonl(ROOT/'subsets.jsonl',subsets)
    matching=dict(status='passed',records=len(checks),state_records=sum(r['task']=='state' for r in checks),different_targets=changed,
        same_inputs=True,same_target_structure=True,same_token_lengths=True,assistant_end_supervised=True,
        supervised_tokens=sum(r['supervised_tokens'] for r in checks),input_tokens=sum(r['input_tokens'] for r in checks),
        auxiliary_tokens=sum(r['auxiliary_tokens'] for r in checks),matched_tokens_sha256=sha256(ROOT/'matched_tokens.jsonl'),subsets_sha256=sha256(ROOT/'subsets.jsonl'))
    write_json(ROOT/'matching.json',matching)
    protocol['matching_sha256']=sha256(ROOT/'matching.json');protocol['primary_comparison']='M_ID - M_REP paired correctness'
    protocol['subsets']='frozen same/opposite identity vs screen answer; old/new dev; body/screen left/right'
    write_json(ROOT/'protocol.json',protocol)


def train(group,smoke=False):
    p=verify()
    if group not in ('M_ID','M_REP'): raise ValueError('train group')
    index=ROOT/f'{"smoke" if smoke else "training"}_{group}.json'
    if index.exists(): raise FileExistsError('preserve prior run index')
    output=Path('artifacts/runs')/run_id('identity_match_'+group+('_smoke' if smoke else '_train'));output.mkdir(parents=True)
    write_json(index,dict(path=str(output),status='starting'))
    try:
        gpu=claim_gpu();write_json(output/'gpu.json',gpu)
        from .provenance import snapshot
        write_json(output/'config.json',dict(protocol=p,protocol_sha256=sha256(ROOT/'protocol.json'),group=group,smoke=smoke,provenance=snapshot(output,p['model'])))
        import torch
        from PIL import Image
        from peft import LoraConfig,get_peft_model
        from transformers import AutoModelForImageTextToText,AutoProcessor,set_seed
        set_seed(p['seed']);torch.set_num_threads(4)
        processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
        processor.image_processor.max_pixels=p['max_pixels'];processor.image_processor.size['longest_edge']=p['max_pixels']
        model=AutoModelForImageTextToText.from_pretrained(p['model'],local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        targets=[n for n,m in model.named_modules() if 'language_model' in n and n.rsplit('.',1)[-1] in {'q_proj','k_proj','v_proj','o_proj','in_proj_qkv'} and isinstance(m,torch.nn.Linear)]
        if not targets: raise ValueError('no LoRA targets')
        model=get_peft_model(model,LoraConfig(r=p['lora_rank'],lora_alpha=p['lora_alpha'],lora_dropout=0,target_modules=targets,task_type='CAUSAL_LM'))
        initial=parameter_hash(model)
        model.config.use_cache=False;model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads();model.train()
        params=[v for v in model.parameters() if v.requires_grad]
        if any(v.requires_grad for n,v in model.named_parameters() if 'visual' in n): raise ValueError('vision must be frozen')
        optimizer=torch.optim.AdamW(params,lr=p['learning_rate'],weight_decay=p['weight_decay'],betas=tuple(p['adam_betas']),eps=p['adam_eps'])
        rows=read_jsonl(ROOT/f'train_{group}.jsonl');rows=smoke_rows(rows) if smoke else rows
        accumulation=p['gradient_accumulation'];optimizer.zero_grad(set_to_none=True)
        started=time.perf_counter();tokens=0;input_tokens=0;visual_tokens=0;losses=[]
        write_json(output/'initialization.json',dict(base=p['model'],base_revision=p['model_download']['resolved_revision'],initial_trainable_sha256=initial,seed=p['seed'],initialized_from_adapter=False))
        with (output/'steps.jsonl').open('x') as stream:
            for i,row in enumerate(rows):
                with Image.open(row['image']) as source:image=source.convert('RGB')
                user=dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=row['prompt'])])
                answer=dict(role='assistant',content=[dict(type='text',text=json.dumps(row['target'],ensure_ascii=False))])
                prefix=processor.apply_chat_template([user],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt')
                batch=processor.apply_chat_template([user,answer],tokenize=True,add_generation_prompt=False,enable_thinking=False,return_dict=True,return_tensors='pt').to(model.device)
                length=prefix['input_ids'].shape[1]
                if not torch.equal(batch['input_ids'][0,:length].cpu(),prefix['input_ids'][0]):raise ValueError('unsafe masking')
                labels=batch['input_ids'].clone();labels[:,:length]=-100
                count=int((labels!=-100).sum());tokens+=count;input_tokens+=length
                visual=int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2);visual_tokens+=visual
                target_ids=labels[0,length:].tolist()
                if count==0 or processor.tokenizer.convert_tokens_to_ids('<|im_end|>') not in target_ids:raise ValueError('missing assistant/end target')
                loss=model(**batch,labels=labels).loss
                if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                (loss/accumulation).backward();losses.append(float(loss.detach()))
                stepped=(i+1)%accumulation==0
                if stepped:
                    step=(i+1)//accumulation
                    factor=min(step/p['warmup_steps'],max(0,(p['optimizer_steps']-step)/(p['optimizer_steps']-p['warmup_steps'])))
                    for opt_group in optimizer.param_groups:opt_group['lr']=p['learning_rate']*factor
                    torch.nn.utils.clip_grad_norm_(params,p['gradient_clip'],error_if_nonfinite=True);optimizer.step();optimizer.zero_grad(set_to_none=True)
                record=dict(optimizer_stepped=stepped,learning_rate=optimizer.param_groups[0]['lr'],micro_step=i+1,sample_id=row['sample_id'],slot=row['slot'],task=row['task'],loss=losses[-1],
                    auxiliary_tokens=len(processor.tokenizer.encode(row['target']['state']['auxiliary_side'],add_special_tokens=False)) if row['task']=='state' else 0,
                    supervised_tokens=count,input_tokens=length,visual_tokens=visual,optimizer_step=(i+1)//accumulation,seconds=time.perf_counter()-started)
                stream.write(json.dumps(record)+'\n');stream.flush()
                if stepped:write_json(output/'status.json',dict(status='training',**record));print(json.dumps(record),flush=True)
        final=parameter_hash(model)
        if initial==final:raise ValueError('weights did not update')
        model.save_pretrained(output/'adapter');processor.save_pretrained(output/'adapter')
        adapter={str(f.relative_to(output)):sha256(f) for f in sorted((output/'adapter').glob('*')) if f.is_file()}
        summary=dict(status='smoke_complete' if smoke else 'training_complete',group=group,micro_steps=len(rows),optimizer_steps=len(rows)//accumulation,
            supervised_tokens=tokens,input_tokens=input_tokens,visual_tokens=visual_tokens,seconds=time.perf_counter()-started,
            mean_loss=sum(losses)/len(losses),peak_gpu_bytes=torch.cuda.max_memory_allocated(),trainable_parameters=sum(v.numel() for v in params),
            initial_trainable_sha256=initial,final_trainable_sha256=final,lora_targets=targets,adapter_sha256=adapter,evidence_verified=False)
        write_json(output/'training.json',summary);write_json(output/'status.json',summary);write_json(index,dict(path=str(output),**summary))
    except Exception as exc:
        write_json(output/'status.json',dict(status='failed',error=repr(exc)));write_json(index,dict(path=str(output),status='failed',error=repr(exc)));raise


def evaluate(group):
    p=verify();adapter=None;training=None
    if group not in p['groups']:raise ValueError('evaluation group')
    if group!='BASE':
        training=json.loads((ROOT/f'training_{group}.json').read_text())
        if training['status']!='training_complete' or training['micro_steps']!=1280 or training['optimizer_steps']!=160:raise ValueError('incomplete training')
        for path,digest in training['adapter_sha256'].items():
            if sha256(Path(training['path'])/path)!=digest:raise ValueError('adapter changed')
        adapter=str(Path(training['path'])/'adapter')
    index=ROOT/f'evaluation_{group}.json'
    if index.exists():raise FileExistsError('preserve evaluation')
    output=Path('artifacts/runs')/run_id('identity_match_'+group+'_eval');output.mkdir(parents=True)
    write_json(index,dict(path=str(output),status='starting'))
    try:
        write_json(output/'gpu.json',claim_gpu())
        from .provenance import snapshot
        write_json(output/'config.json',dict(group=group,training=training,protocol_sha256=sha256(ROOT/'protocol.json'),provenance=snapshot(output,p['model'])))
        import torch
        from transformers import set_seed
        from .model import HFPolicy
        set_seed(p['seed']);torch.set_num_threads(4)
        policy=HFPolicy(p['model'],max_new_tokens=p['max_new_tokens'],max_pixels=p['max_pixels'],adapter=adapter)
        items=read_jsonl(ROOT/'eval_inputs.jsonl')
        with (output/'predictions.jsonl').open('x') as stream:
            for i,item in enumerate(items):
                torch.cuda.reset_peak_memory_stats()
                raw=policy.generate([item['image']],item['prompt']);answer,reason=parse(raw['text'])
                record=dict(sample_id=item['sample_id'],split=item['split'],group=group,model_input=dict(question=item['question'],observations={}),
                    image_path=item['image'],image_sha256=item['image_sha256'],prompt_sha256=item['prompt_sha256'],raw=raw,semantic_answer=answer,reason=reason)
                stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
                write_json(output/'status.json',dict(status='inference',records=i+1,split=item['split']))
                if (i+1)%20==0:print(group,i+1,len(items),flush=True)
        write_json(output/'status.json',dict(status='complete',records=len(items)))
        write_json(index,dict(path=str(output),status='complete',records=len(items),raw_sha256=sha256(output/'predictions.jsonl')))
    except Exception as exc:
        write_json(output/'status.json',dict(status='failed',error=repr(exc)));write_json(index,dict(path=str(output),status='failed',error=repr(exc)));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','verify','train','evaluate'])
    parser.add_argument('--group',choices=['M_ID','M_REP']);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.action=='prepare':prepare();print('prepared')
    elif args.action=='verify':verify();print('verified')
    elif args.action=='train':train(args.group,args.smoke)
    else:evaluate(args.group)
