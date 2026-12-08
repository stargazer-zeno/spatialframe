"""Measure frozen train-only original and dual-stream cyclic forwards. Usage: RUN SEED.

Receipts include original-axis predictions, unpooled letter logits, actual visual
tokens, CUDA elapsed time and peak allocated memory for each matched condition.
"""
import json
import math
from pathlib import Path
import sys
import time
import torch
from PIL import Image
from native_chain_scores import SEEDS,load_new_model,rotations
from paper_p1_ablate import aligned,gate,text_body
from paper_p1_direct import MODELS,digest,save
from paper_p2_evidence import joint,read


def evidence_text(item,prior):
    g=item['geo']
    flags=list(g['flags'])
    if prior['missing']:
        flags.append('missing_hard_match' if item['family'].startswith('animal') else 'missing_hard_side')
    def compact(value):
        if isinstance(value,float):return round(value,3)
        if isinstance(value,list):return [compact(v) for v in value]
        if isinstance(value,dict):return {k:compact(v) for k,v in value.items()}
        return value
    content={k:compact(g[k]) for k in ('center','box','sides','orientation','distance_margin','envelope_margin','rank','gap')}
    content['flags']=flags
    return '<evidence>'+json.dumps(content,separators=(',',':'))+'</evidence>'


def crop_view(im,box):
    if not box:return None
    w,h=im.size
    return im.crop((math.floor(w*box[0]),math.floor(h*box[1]),math.ceil(w*box[2]),math.ceil(h*box[3])))


def measure(model,proc,images,item,evidence):
    messages=[]
    orders=list(rotations(item['options']))
    for _,_,opts in orders:
        text='\n'.join([item['question'],*([evidence] if evidence else []),*opts,'Answer with the option letter only.'])
        messages.append([dict(role='user',content=[*[dict(type='image',image=im) for im in images],dict(type='text',text=text)])])
    batch=proc.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,
                                   padding=True,return_dict=True,return_tensors='pt').to(model.device)
    grid=batch.image_grid_thw.cpu().tolist()
    visual=[math.prod(v)//proc.image_processor.merge_size**2 for v in grid]
    assert all(math.prod(v)*proc.image_processor.patch_size**2<=262144 for v in grid)
    assert len(grid)==len(orders)*len(images)
    assert int((batch.input_ids==proc.image_token_id).sum())==sum(visual)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    start.record()
    logits=model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1,32:32+len(orders)].float()
    end.record();end.synchronize()
    assert torch.isfinite(logits).all()
    return dict(logits=logits.tolist(),visual_tokens=sum(visual),per_image_tokens=visual[:len(images)],
                input_tokens=int(batch.attention_mask.sum()),gpu_ms=start.elapsed_time(end),
                peak_allocated_bytes=torch.cuda.max_memory_allocated())


def predict(run,seed):
    assert seed in SEEDS
    seals=read(run/'public_seal.json')
    for name in ('public_train.json',f'prior_{seed}.json'):
        assert digest(run/name)==seals[name]
    frozen=read(joint.OLD/'protocol.json')['weights']
    adapter=next(a for a in frozen['adapters'] if a['seed']==seed)
    path=Path(adapter['adapter'])
    assert digest(path)==adapter['sha256'] and digest(path.parent/'adapter_config.json')==adapter['adapter_config_sha256']
    model,proc,gpu=load_new_model(MODELS/'Qwen3.5-4B',path.parent)
    proc.tokenizer.padding_side='left'
    out=run/str(seed)
    protocol=dict(seed=seed,gpu=gpu,adapter=adapter['sha256'],base=digest(MODELS/'Qwen3.5-4B/.spatialframe-download.json'),
                  bank=digest(run/'public_seal.json'),code=digest(Path(__file__)),protocol=digest(run/'protocol.json'))
    if (out/'identity.json').exists():assert protocol==read(out/'identity.json')
    else:save(out/'identity.json',protocol)
    rows=read(run/'public_train.json')
    priors=read(run/f'prior_{seed}.json')
    with torch.inference_mode():
        with Image.open(rows[0]['image']) as first:measure(model,proc,[first.convert('RGB')],rows[0],None)
        for i,(item,prior) in enumerate(zip(rows,priors,strict=True)):
            assert item['id']==prior['id']
            dest=out/'rows'/(item['id']+'.json')
            if dest.exists():continue
            with Image.open(item['image']) as src:im=src.convert('RGB')
            images=[im]
            crop=crop_view(im,item['geo']['crop']) if prior['use'] else None
            if crop is not None:images.append(crop)
            context=evidence_text(item,prior) if prior['use'] else None
            def raw():return measure(model,proc,[im],item,None)
            def dual():return measure(model,proc,images,item,context)
            if prior['use'] and i%2:
                new=dual();base=raw()
            else:
                base=raw();new=dual() if prior['use'] else base
            preds=[]
            for shift,order,opts in rotations(item['options']):
                v=aligned(new['logits'],shift)
                preds.append(order[gate.public_raw_choice(v,[text_body(o) for o in opts])])
            save(dest,dict(id=item['id'],seed=seed,original=base,dual=new,crop=bool(crop),evidence=context,
                predictions=preds if prior['use'] else prior['init'],single_order=[order[max(range(len(opts)),key=new['logits'][s].__getitem__)] for s,order,opts in rotations(item['options'])]))
            if i%100==0:print(seed,i,flush=True)
    paths=sorted((out/'rows').glob('*.json'))
    assert len(paths)==len(rows)==2247
    save(out/'seal.json',{p.name:digest(p) for p in paths})


if __name__=='__main__': predict(Path(sys.argv[1]),int(sys.argv[2]))
