"""Match visible mask area after drawing GigaHands rings for MQ17.

Run mq17_area.py check PLAN, or infer PLAN MODEL NEW_OUTPUT on a single
device. The 76 fixed frames and prompt order are inherited from the main run.
"""
import argparse
from functools import lru_cache
from pathlib import Path
import json
import os
import time

import numpy as np
from PIL import Image
from mq8_data import checked, digest, dump
from mq8_vlm import tag
from mq16_features import REVISIONS, TOKENS, PIXELS
from mq17_data import SEED, check, render


@lru_cache(None)
def radial_order(d):
    y,x=np.indices((d,d))*2-(d-1)
    # Lexicographic priority: Chebyshev radius, squared radius, raster order.
    return np.lexsort((np.arange(d*d), (x*x+y*y).ravel(), np.maximum(abs(x),abs(y)).ravel()))


def compact(side, pixels):
    check(0<pixels<=side*side,'pixel count')
    a=np.zeros((side,side),np.uint8)
    a.ravel()[radial_order(side)[:pixels]]=255
    return Image.fromarray(a)


def corrected(row, photo):
    """Keep ring pixels outside both measured mask supports."""
    points=row['points']
    rings=tag(Image.new('RGB',photo.size),points,0).convert('L')
    output={}
    for i in ('0','1'):
        x,y,d=row['masks']['hand'+i]
        a,b,w=row['masks']['hand_ref'+i]
        check(w==d and rings.crop((a,b,a+d,b+d)).getbbox() is None,'reference overdraw')
        n=rings.crop((x,y,x+d,y+d)).histogram()[0]
        patch=compact(d,n)
        check(patch.histogram()[255]==n,'wrong effective area')
        img=photo.copy()
        img.paste((128,128,128),(a,b,a+d,b+d),patch)
        output['hand_ref'+i]=img
    return output


def stream(plan):
    rows=checked(plan,'items.jsonl','seal.json')
    fixed=[(i,r) for i,r in enumerate(rows) if r['group']=='fixed']
    check([i for i,_ in fixed]==list(range(184,260)),'fixed order')
    for i,r in fixed:
        with Image.open(r['image']) as f:
            images=corrected(r,f.convert('RGB'))
        batch=[]
        for (_,key,j),text,im in render([r]):
            if key in images:
                im=tag(images[key],r['points'],j)
            batch.append(([i,key,j],text,im))
        check(len(batch)==10,'fixed batch')
        yield batch


def audit(plan):
    rows=checked(plan,'items.jsonl','seal.json')
    counts=[]
    for r in rows:
        if r['group']!='fixed':
            continue
        black=Image.new('RGB',(1280,720))
        images=corrected(r,black)
        for i in ('0','1'):
            x,y,d=r['masks']['hand'+i]
            real=black.copy()
            real.paste((128,128,128),(x,y,x+d,y+d))
            for j in (0,1):
                # Neither ring color has a red-channel value of 128.
                def gray(img):
                    return tag(img,r['points'],j).getchannel('R').histogram()[128]
                n=gray(real)
                check(n==gray(images['hand_ref'+i]) and n>0,'visible area mismatch')
                counts.append(n)
    check(len(counts)==304,'checked coverage')
    print('equal supports',len(counts),min(counts),max(counts))


def infer(plan,path,out):
    import torch
    import transformers
    t=time.monotonic()
    out.mkdir()
    check(torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>55*1024**3,'device')
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    small=path.name=='Qwen3.5-4B'
    if small:
        cls=transformers.Qwen3_5ForConditionalGeneration
        rev=json.loads(Path('artifacts/paired_diagnostic_v2/model_manifest.json').read_bytes())['resolved_revision']
    else:
        cls=transformers.AutoModelForImageTextToText
        meta=json.loads((path/'.download/final-audit.json').read_bytes())
        check(meta['result']=='PASS','weight integrity')
        rev=meta['revision']
    check(rev==REVISIONS[path.name],'wrong model')
    pro=transformers.AutoProcessor.from_pretrained(path,local_files_only=True)
    pro.tokenizer.padding_side='left'
    pro.image_processor.size['shortest_edge']=PIXELS[0]
    pro.image_processor.size['longest_edge']=PIXELS[1]
    ids=[pro.tokenizer.encode(v,add_special_tokens=False) for v in TOKENS]
    check(all(len(x)==1 for x in ids),'tokenization')
    model=cls.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                              attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    weights=model.get_output_embeddings().weight[[x[0] for x in ids]].float().detach()
    dump(out/'config.json',dict(pid=os.getpid(),host=os.uname().nodename,model=path.name,
        revision=rev,ids=ids,torch=torch.__version__,transformers=transformers.__version__,
        seed=SEED,pixels=PIXELS,labels=TOKENS,batch=10,dtype='bfloat16',attention='sdpa',
        jobs=digest(plan/'items.jsonl'),code=digest(Path(__file__))))
    template={'enable_thinking':False} if small else {}
    total=0
    with torch.inference_mode(),(out/'outputs.jsonl').open('x') as f:
        for batch in stream(plan):
            texts=[]
            images=[]
            for _,text,image in batch:
                content=[dict(type='image'),dict(type='text',text=text)]
                texts.append(pro.apply_chat_template([dict(role='user',content=content)],
                             tokenize=False,add_generation_prompt=True,**template))
                images.append(image)
            x=pro(text=texts,images=images,padding=True,return_tensors='pt').to('cuda')
            counts=(x['input_ids']==model.config.image_token_id).sum(1)
            check((counts>0).all() and x['attention_mask'][:,-1].all() and
                  torch.equal(counts,x['image_grid_thw'].prod(1)//pro.image_processor.merge_size**2),
                  'missing image')
            y=model.model(**x,use_cache=False,output_hidden_states=True)
            z=y.last_hidden_state[:,-1].float()@weights.T
            check(z.shape==(10,6) and torch.isfinite(z).all(),'invalid scores')
            for (key,_,_),scores in zip(batch,z.tolist()):
                print(json.dumps(dict(key=key,scores=scores)),file=f)
            del y,x
            total+=10
            if total%100==0:
                print('contexts',total,round(time.monotonic()-t,1),flush=True)
    check(total==760,'incomplete')
    dump(out/'seal.json',dict(n=total,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),
        files={k:digest(out/k) for k in ['config.json','outputs.jsonl']}))
    print('sealed',total)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['check','infer'])
    p.add_argument('plan',type=Path)
    p.add_argument('model',type=Path,nargs='?')
    p.add_argument('out',type=Path,nargs='?')
    args=p.parse_args()
    if args.mode=='check':
        audit(args.plan)
    else:
        if not args.model or not args.out:
            p.error('infer requires MODEL and NEW_OUTPUT')
        infer(args.plan,args.model,args.out)
