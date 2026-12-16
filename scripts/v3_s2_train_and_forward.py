"""Train one-epoch S2 cross-fits and deployment adapters on one gpuq GPU.

Usage: v3_s2_train_and_forward.py RUN MODEL. Each complete adapter and forward
is bound to its corpus, code, model and configuration before reuse.
"""
import argparse
import io
from importlib.metadata import version
import json
import math
import os
import random
import re
import socket
import uuid
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

from v2_r3_train import restore_fp32
from v3_s1_extract_and_baseline import ASSETS, checked, digest, save_new
from v3_s1_recount import file_hash
from v3_s2_build_corpus import atom

MODELS = {'Qwen3.5-4B':(20261125,20261126,20261127),'Qwen2.5-VL-7B-Instruct':(20261125,)}
SEED=20261125


def prompt(row,shift):
    opts=row['options']
    n=len(opts)
    proposed=row['proposal']
    if proposed is not None and not 0<=proposed<n:
        raise ValueError('invalid proposed option')
    slot='none' if proposed is None else chr(65+(proposed-shift)%n)
    lines=[row['question'],f"<spatial_frame>{row['frame']}/{row['relation']}</spatial_frame>",
           f"<up_sympl>proposed_slot={slot}; margin={row['margin']:.2f}; flags={','.join(row['flags'])}; hint={row['hint']}</up_sympl>"]
    for j in range(n):
        value=re.sub(r'^\s*[A-Z][.)]\s*','',opts[(j+shift)%n])
        lines.append(f'{chr(65+j)}. {value}')
    return '\n'.join([*lines,'Answer with the option letter only.'])


def images(run,row):
    def decode(data):
        with Image.open(io.BytesIO(data)) as im:
            return im.convert('RGB')
    frames=[decode(checked(ASSETS/a['image'],a['image_sha256'])) for a in row['assets']]
    if row['crops']:
        frames=[frames[0].crop(box) for box in row['crops']]
    if len(frames)>1:
        height=min(448,max(im.height for im in frames))
        tiles=[im.resize((max(1,round(height*im.width/im.height)),height),Image.Resampling.LANCZOS) for im in frames]
        scene=Image.new('RGB',(sum(im.width for im in tiles),height))
        x=0
        for im in tiles:
            scene.paste(im,(x,0))
            x+=im.width
    else:
        scene=frames[0]
    canvas=decode(checked(run/row['canvas'],row['canvas_sha256']))
    return scene,canvas.resize((384,384),Image.Resampling.LANCZOS)


def messages(run,row,shifts):
    scene,canvas=images(run,row)
    return [[dict(role='user',content=[dict(type='image',image=scene),dict(type='image',image=canvas),
                 dict(type='text',text=prompt(row,s))])] for s in shifts]


def batch_logits(net,proc,msgs):
    template={'enable_thinking':False} if 'enable_thinking' in str(proc.chat_template) else {}
    batch=proc.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,
           return_tensors='pt',return_dict=True,processor_kwargs={'padding':True},**template).to(net.device)
    return net(**batch,use_cache=False,logits_to_keep=1).logits[:,-1].float()


def logits(net,proc,run,row,shifts):
    return batch_logits(net,proc,messages(run,row,shifts))


def tokens(proc,n):
    ids=[proc.tokenizer.encode(chr(65+i),add_special_tokens=False) for i in range(n)]
    if any(len(v)!=1 for v in ids) or len({v[0] for v in ids})!=n:
        raise ValueError('letters must be distinct single tokens')
    return [v[0] for v in ids]


def partition(rows,fold):
    train=[r for r in rows if fold is None or r['fold']!=fold]
    held=[r for r in rows if r['fold']==fold]
    if fold is not None and (not held or not train):
        raise ValueError('empty fold')
    for key in ('source_group','parent'):
        if {r[key] for r in train} & {r[key] for r in held}:
            raise ValueError('fold leakage')
    return train,held


def fit(run,path,model_name,proc,rows,labels,seed,identity):
    model_path=Path('/root/nas/model')/model_name
    model=AutoModelForImageTextToText.from_pretrained(model_path,dtype=torch.bfloat16,local_files_only=True,
                    device_map={'':0},attn_implementation='sdpa')
    cfg=path/'receipt.json'
    if cfg.exists():
        rec=json.loads(cfg.read_bytes())
        if rec['identity']!=identity or any(file_hash(path/k)!=v for k,v in rec['files'].items()):
            raise ValueError('adapter resume identity mismatch')
        net=PeftModel.from_pretrained(model,path)
        restore_fp32(net,'default',path)
        return net.eval()
    tmp=path.with_name(path.name+'.partial-'+uuid.uuid4().hex[:10])
    tmp.mkdir(parents=True)
    set_seed(seed)
    projections={'q_proj','k_proj','v_proj','o_proj','in_proj_qkv'}
    targets=[n for n,m in model.named_modules() if 'language_model' in n and n.split('.')[-1] in projections and isinstance(m,torch.nn.Linear)]
    if not targets:
        raise ValueError('no language projections')
    net=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0,target_modules=targets,task_type='CAUSAL_LM'))
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    net.enable_input_require_grads()
    params=[p for p in net.parameters() if p.requires_grad]
    if any(p.dtype!=torch.float32 for p in params):
        raise ValueError('LoRA dtype')
    opt=torch.optim.AdamW(params,lr=2e-5,weight_decay=0)
    rng=random.Random(seed)
    order=rows.copy()
    rng.shuffle(order)
    net.train()
    with (tmp/'steps.jsonl').open('x',buffering=1) as stream:
        for start in range(0,len(order),16):
            group=order[start:start+16]
            opt.zero_grad(set_to_none=True)
            total=0.
            microbatch=4 if model_name=='Qwen3.5-4B' else 2
            for offset in range(0,len(group),microbatch):
                chats=[]
                targets=[]
                for row in group[offset:offset+microbatch]:
                    n=len(row['options'])
                    shift=rng.randrange(n)
                    chats.extend(messages(run,row,[shift]))
                    targets.append(tokens(proc,n)[(labels[row['id']]-shift)%n])
                pred=batch_logits(net,proc,chats)
                loss=torch.nn.functional.cross_entropy(pred,torch.tensor(targets,device=net.device),reduction='sum')
                (loss/len(group)).backward()
                total+=loss.detach().item()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            stream.write(json.dumps(dict(step=start//16+1,loss=total/len(group),norm=norm.item()))+'\n')
    del opt
    net.eval()
    net.gradient_checkpointing_disable()
    with torch.inference_mode():
        before=logits(net,proc,run,rows[0],[0])
    net.save_pretrained(tmp,safe_serialization=True)
    net.delete_adapter('default')
    net.load_adapter(tmp,adapter_name='default')
    restore_fp32(net,'default',tmp)
    net.set_adapter('default')
    net.eval()
    with torch.inference_mode():
        after=logits(net,proc,run,rows[0],[0])
    if not torch.equal(before,after):
        raise ValueError('reload vocabulary logits mismatch')
    arrays=[v.cpu().numpy() for v in (before,after)]
    np.savez_compressed(tmp/'reload_logits.npz',before=arrays[0],after=arrays[1])
    fingerprints=[digest(a.tobytes()) for a in arrays]
    save_new(tmp/'receipt.json',dict(identity=identity,ids=[r['id'] for r in order],seed=seed,
             steps=math.ceil(len(rows)/16),reload_vocab_sha256=fingerprints,reload_max_abs=0.,
             host=socket.gethostname(),gpu=torch.cuda.get_device_name(),job=os.environ['GPUQ_JOB_ID'],
             files={p.name:file_hash(p) for p in tmp.iterdir() if p.is_file()}))
    tmp.rename(path)
    return net


@torch.inference_mode()
def collect(run,path,net,proc,rows,identity):
    receipt=path.with_suffix('.receipt.json')
    if receipt.exists():
        rec=json.loads(receipt.read_bytes())
        if rec['identity']!=identity or rec['sha256']!=file_hash(path):
            raise ValueError('forward resume mismatch')
        return
    tmp=path.with_name(path.name+'.partial-'+uuid.uuid4().hex[:10])
    with tmp.open('x',buffering=1) as stream:
        for row in rows:
            n=len(row['options'])
            z=logits(net,proc,run,row,range(n))[:,tokens(proc,n)]
            if list(z.shape)!=[n,n] or not torch.isfinite(z).all():
                raise ValueError('invalid cyclic logits')
            stream.write(json.dumps(dict(id=row['id'],logits=z.tolist()))+'\n')
    tmp.replace(path)
    save_new(receipt,dict(identity=identity,sha256=file_hash(path),count=len(rows)))


def main(run,name):
    if not os.environ.get('GPUQ_JOB_ID') or torch.cuda.device_count()!=1 or torch.cuda.mem_get_info()[0]<18*2**30:
        raise RuntimeError('one allocated GPU with 18 GiB free required')
    torch.set_num_threads(3)
    train=json.loads((run/'train_release.json').read_bytes())
    labels=json.loads((run/'labels_release.json').read_bytes())
    evaluation=json.loads((run/'eval.json').read_bytes())
    proc=AutoProcessor.from_pretrained(Path('/root/nas/model')/name,local_files_only=True)
    proc.tokenizer.padding_side='left'
    proc.image_processor.max_pixels=200704
    proc.image_processor.size['longest_edge']=200704
    blind=run/'blind'
    blind.mkdir(exist_ok=True)
    weights=run/'weights'/name
    weights.mkdir(parents=True,exist_ok=True)
    files={k:file_hash(run/k) for k in ('train_release.json','labels_release.json','eval.json','corpus_release.json','protocol.json','preflight.json')}
    preflight=json.loads((run/'preflight.json').read_bytes())
    if preflight['pixel_overlap'] or preflight['cross_fold_pixels'] or any(files[k]!=v for k,v in preflight['files'].items()):
        raise ValueError('preflight mismatch')
    corpus=json.loads((run/'corpus_release.json').read_bytes())
    if any(files[k]!=v for k,v in corpus['files'].items()) or len(train)!=len(labels) or len(evaluation)!=12129:
        raise ValueError('corpus input identity')
    model_dir=Path('/root/nas/model')/name
    # Fingerprint the actual base once per invocation, including all shards.
    base={p.name:file_hash(p) for p in sorted(model_dir.iterdir()) if p.is_file() and (p.suffix in ('.safetensors','.json','.jinja') or p.name=='merges.txt')}
    if name.startswith('Qwen2.5'):
        manifest=json.loads(checked(model_dir/'symguard_snapshot.json','743fe797a3669504d321814da74cfcdafd5a5e6e6aa1ee8cd358798c2f06c24d'))
        expected=manifest['files']
    else:
        expected={x['name']:x['sha256'] for x in json.loads((model_dir/'.spatialframe-download.json').read_bytes())['files']}
        expected.update({'model.safetensors-00001-of-00002.safetensors':'26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61',
                         'model.safetensors-00002-of-00002.safetensors':'cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188'})
    if any(base.get(k)!=v for k,v in expected.items() if k.endswith(('.safetensors','.json','.jinja')) or k=='merges.txt'):
        raise ValueError('base fingerprint mismatch')
    code={p.name:file_hash(p) for p in (Path(__file__),Path(__file__).with_name('v3_s2_build_corpus.py'),Path(__file__).with_name('v2_r3_train.py'))}
    versions={pkg:version(pkg) for pkg in ('torch','transformers','peft','Pillow','safetensors')}
    folds=[]
    for fold,seed in [*((f,SEED) for f in range(5)),*((None,s) for s in MODELS[name])]:
        tag=f'fold_{fold}' if fold is not None else f'seed_{seed}'
        rows,held=partition(train,fold)
        identity=dict(model=name,base=base,code=code,inputs=files,versions=versions,tag=tag,seed=seed)
        print('fit',name,tag,len(rows),flush=True)
        net=fit(run,weights/tag,name,proc,rows,labels,seed,identity)
        dest=blind/(name+'_'+tag+'.jsonl')
        collect(run,dest,net,proc,held if fold is not None else evaluation,dict(**identity,adapter=file_hash(weights/tag/'receipt.json')))
        del net
        torch.cuda.empty_cache()
        if fold is not None:
            folds.append(dest)
            if fold==4:
                atom(blind/('oof_'+name+'.jsonl'),b''.join(p.read_bytes() for p in folds))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('model',choices=[*MODELS,'both'])
    args=parser.parse_args()
    for model_name in MODELS if args.model=='both' else [args.model]:
        main(args.run,model_name)
