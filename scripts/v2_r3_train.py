"""Run R3 smoke, three warm starts and blind collection on one CUDA device.

Usage: v2_r3_train.py RUN, after v2_r3_build_data. Writes LoRA weights, smoke
and training receipts and per-order blind scores. One base stays in memory.
"""
import math
import os
import socket
import sys
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import set_seed

from mirrorframe.local_selector_v2 import Selector
from v2_r3_build_data import SEEDS, ROOT, checked, digest, fault, read, summary, write

BASE = Path('/root/nas/model/Qwen3.5-4B')


def get_view(row, mode, seed, kind):
    if kind in ('direct','remove'):
        return None
    view = row['local'] if mode=='local' else row['hybrid'][str(seed)]
    return view if kind=='clean' else fault(view,kind,row['candidates'])


def fitted(image, limit):
    # Give the processor a grid-aligned canvas. Verify its actual token grid below.
    scale = min(1., math.sqrt(limit/(image.width*image.height)))
    w,h = [max(32,math.floor(v*scale/32)*32) for v in image.size]
    w = min(w,limit//h//32*32) if h<=limit//32 else 32
    h = min(h,limit//w//32*32)
    return image.resize((w,h),Image.Resampling.LANCZOS)


def messages(row, view, shifts):
    with Image.open(row['image']) as src:
        image = src.convert('RGB')
    images = [fitted(image,262144)]
    if view and view['box']:
        x,y,u,v = view['box']
        dx,dy = .35*(u-x),.35*(v-y)
        box = (math.floor(max(0,x-dx)*image.width),math.floor(max(0,y-dy)*image.height),
               math.ceil(min(1,u+dx)*image.width),math.ceil(min(1,v+dy)*image.height))
        images.append(fitted(image.crop(box),131072))
    out = []
    for shift in shifts:
        opts = row['options']
        lines = [row['question']]
        if view:
            lines.append(summary(view,row['frame']))
        lines.extend(f'{"ABCD"[j]}. {opts[(j+shift)%len(opts)]}' for j in range(len(opts)))
        lines.append('Answer with the option letter only.')
        content = [dict(type='image',image=img) for img in images]
        content.append(dict(type='text',text='\n'.join(lines)))
        out.append([dict(role='user',content=content)])
    return out


def encode(proc, msgs, device):
    batch = proc.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,
        enable_thinking=False,processor_kwargs={'padding':True},return_dict=True,return_tensors='pt')
    limits = [limit for msg in msgs for limit in (262144,131072)[:len(msg[0]['content'])-1]]
    for grid,limit in zip(batch.image_grid_thw.tolist(),limits,strict=True):
        if math.prod(grid)*proc.image_processor.patch_size**2>limit:
            raise ValueError('Vision grid exceeds budget')
    return batch.to(device)


def supervised(model,proc,bank,samples,seed):
    msgs = []
    targets = []
    for sample in samples:
        row = bank[sample['id']]
        view = get_view(row,sample['mode'],seed,sample['kind'])
        if sample['kind']!='direct' and view is None:
            raise ValueError('Unavailable scheduled perturbation')
        msgs.extend(messages(row,view,[sample['shift']]))
        targets.append(proc.tokenizer.convert_tokens_to_ids(sample['target']))
    batch = encode(proc,msgs,model.device)
    suffix = proc.tokenizer.encode('<|im_start|>assistant\n<think>\n\n</think>\n\n',add_special_tokens=False)
    if batch.input_ids[:,-len(suffix):].tolist()!=[suffix]*len(samples):
        raise ValueError('Assistant response boundary changed')
    # The single supervised token follows the generation prefix. Selecting the
    # final predictor position avoids materializing prompt-token vocabulary logits.
    labels = torch.full((len(samples),batch.input_ids.shape[1]+1),-100,device=model.device)
    labels[:,-1] = torch.tensor(targets,device=model.device)
    logits = model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    loss = torch.nn.functional.cross_entropy(logits,labels[labels!=-100])
    return loss,logits.detach()


def restore_fp32(model,name,folder):
    # Bind the original safetensors after PEFT promotes new LoRA modules
    # from the BF16 base dtype, then verify every loaded parameter.
    disk = load_file(str(folder/'adapter_model.safetensors'))
    set_peft_model_state_dict(model,disk,adapter_name=name)
    live = get_peft_model_state_dict(model,adapter_name=name)
    if live.keys()!=disk.keys() or any(not torch.equal(v.cpu(),disk[k]) for k,v in live.items()):
        raise ValueError('Adapter parameters differ from serialized tensors')


def optimize(model,proc,bank,rows,seed,folder,smoke):
    folder.mkdir()
    model.train()
    params = [p for name,p in model.named_parameters() if p.requires_grad]
    if not params or any(p.requires_grad and ('lora_' not in n or 'visual' in n)
                         for n,p in model.named_parameters()):
        raise ValueError('Trainable parameter boundary')
    before = [p.detach().cpu().clone() for p in params]
    opt = torch.optim.AdamW(params,lr=2e-5,weight_decay=0.)
    batches = [[r] for r in rows]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(batches))
    with (folder/'steps.jsonl').open('x',buffering=1) as stream:
        import json
        for i,batch in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            loss,_ = supervised(model,proc,bank,batch,seed)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            stream.write(json.dumps(dict(step=i+1,loss=loss.item(),grad_norm=norm.item()))+'\n')
    delta = sum((p.detach().cpu()-q).abs().sum().item() for p,q in zip(params,before))
    if not math.isfinite(delta) or delta<=0:
        raise ValueError('No finite LoRA update')
    model.eval()
    with torch.inference_mode():
        _,reference = supervised(model,proc,bank,rows[:1],seed)
    name = model.active_adapter
    model.save_pretrained(folder,selected_adapters=[name],safe_serialization=True)
    weights = folder/name if name!='default' else folder
    model.delete_adapter(name)
    model.load_adapter(weights,adapter_name=name,is_trainable=False)
    restore_fp32(model,name,weights)
    model.set_adapter(name)
    model.eval()
    with torch.inference_mode():
        _,reloaded = supervised(model,proc,bank,rows[:1],seed)
    if not torch.equal(reference,reloaded):
        raise ValueError(f'Reload changed vocabulary logits: max_abs={(reference-reloaded).abs().max().item()}')
    write(folder/'receipt.json',dict(seed=seed,smoke=smoke,steps=len(rows),l1_change=delta,
          reload_max_abs=0.,vocab_logits=reference.numel(),supervised_tokens=len(rows),
          weights=digest(weights/'adapter_model.safetensors'),config=digest(weights/'adapter_config.json')))


def main(run):
    from v2_r2_forward import adapter
    from v2_r3_forward_and_gate import collect, seal
    from v2_r3_audit import audit
    corpus = read(run/'corpus_seal.json')
    bank = {r['id']:r for r in read(checked(run/'train_public.json',corpus['train_public.json']))}
    local = Selector(BASE)
    if [local.proc.tokenizer.encode(x,add_special_tokens=False) for x in 'ABCD']!=[[32],[33],[34],[35]]:
        raise ValueError('Letter vocabulary changed')
    write(run/'gpu.json',dict(host=socket.gethostname(),pid=os.getpid(),device=torch.cuda.get_device_name(),
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),base=digest(BASE/'.spatialframe-download.json')))
    model = None
    for index,seed in enumerate((SEEDS[0],*SEEDS)):
        set_seed(seed)
        name = 'smoke' if index==0 else str(seed)
        upstream,_ = adapter('4B',str(seed))
        if model is None:
            model = PeftModel.from_pretrained(local.model,upstream.parent,adapter_name=name,is_trainable=True)
        else:
            model.load_adapter(upstream.parent,adapter_name=name,is_trainable=True)
        restore_fp32(model,name,upstream.parent)
        model.set_adapter(name)
        for n,p in model.named_parameters():
            if 'visual' in n:
                p.requires_grad_(False)
        path = run/f'train_{seed}.json'
        rows = read(checked(path,corpus[path.name]))
        print('training',name,flush=True)
        optimize(model,local.proc,bank,rows[:16] if not index else rows,seed,run/name,not index)
        model.delete_adapter(name)
    audit(run)
    for seed in SEEDS:
        name = str(seed)
        model.load_adapter(run/name/name,adapter_name=name,is_trainable=False)
        restore_fp32(model,name,run/name/name)
        model.set_adapter(name)
        collect(run,model.eval(),local.proc,seed,bank)
        model.delete_adapter(name)
    seal(run)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
