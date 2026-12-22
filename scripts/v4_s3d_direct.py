"""Single-device SpatialReasoner direct-answer baseline. See --help for arguments.

Demo uses one CPU image from the SymPL author. Evaluation requires one gpuq
GPU and the frozen ordered-choice plan. No labels or metadata enter chat.
Only a fully finished dataset produces a seal. Store raw outputs on NAS.
"""
from argparse import ArgumentParser
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import socket
import time

from PIL import Image
import torch

from v4_s3_assets import sha
from v4_s3_population import ASSETS, EXPECTED, checked, write
from v4_s3_replay import inputs,SCOPE_SHA
from v4_s3b_run import example
from v4_s3d_specialist import system_message, options, prompt, validate, PARAMS

PLAN = 'b36ac00beda08a6b5705ae58372e3b8aed9aa3dd022bcc4fdd9f806aea62ef72'
BATCH = 3
BACKEND = '8c15d14ce42a750e0ba83a008816938642ffe14345c89fcbfc4458f1e2ed20ea'


def verify_backend(module):
    root = Path(module.__file__).parent
    digest = sha256()
    for f in sorted(root.rglob('*.py')):
        digest.update(str(f.relative_to(root)).encode()+b'\0'+sha256(f.read_bytes()).digest())
    if module.__version__!='4.49.0.dev0' or digest.hexdigest()!=BACKEND:
        raise ValueError('use the pinned SpatialReasoner transformers sources')
    return BACKEND


def messages(system,text,views):
    return [dict(role='system',content=[dict(type='text',text=system)]),
            dict(role='user',content=[dict(type='image') for _ in range(views)]+[dict(type='text',text=text)])]


def load_jobs(scope,folder,dataset,native):
    plan = json.loads(checked(folder/'plan.json',PLAN))
    if (plan['scope']!=SCOPE_SHA or plan['script']!=sha(Path(__file__).with_name('v4_s3d_specialist.py'))
            or plan['generation']!=PARAMS or not plan['direct_ordered_choices']):
        raise ValueError('incompatible direct evaluation plan')
    jobs = json.loads(checked(folder/(dataset+'.json'),plan['files'][dataset]))
    index,questions = (inputs(scope,k) for k in ('index.json','questions.json'))
    if native:
        jobs = [v for v in jobs if v['turn']==0]
    if len(jobs)!=(EXPECTED[dataset] if native else plan['jobs'][dataset]):
        raise ValueError('incomplete jobs')
    for job in jobs:
        uid = job['uid']
        meta,q = index[uid],questions[uid]
        text = prompt(q['question'],options(q,job['perm']))
        if (meta['dataset']!=dataset or sha256(text.encode()).hexdigest()!=job['text_sha']
                or [a['image_sha256'] for a in meta['assets']]!=job['rgb_files']):
            raise ValueError('changed prompt or view order')
        yield job,text,meta['assets']


def rgb(data):
    with Image.open(io.BytesIO(data)) as im:
        result = im.convert('RGB')
    result.info.clear()
    return result


def generation(model,processor,system,requests,short_demo):
    dialogs = [processor.apply_chat_template(messages(system,text,len(views)),tokenize=False,
                add_generation_prompt=True) for _,text,views in requests]
    images = [image for _,_,views in requests for image in views]
    tensors = processor(text=dialogs,images=images,padding=True,return_tensors='pt').to(model.device)
    params = dict(PARAMS)
    if short_demo:
        params['max_new_tokens']=128
    with torch.inference_mode():
        outputs = model.generate(**tensors,**params)
    ids = outputs[:,tensors.input_ids.size(1):]
    texts = processor.batch_decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return [(text, int((seq!=processor.tokenizer.pad_token_id).sum().item())) for text,seq in zip(texts,ids,strict=True)]


def execute(model_root,archive,out,scope=None,folder=None,dataset=None,native=False,sympl_root=None,full=False):
    cpu = dataset is None
    short_demo = cpu and not full
    if not cpu and (torch.cuda.device_count()!=1 or not os.getenv('GPUQ_JOB_ID') or not os.getenv('CUDA_VISIBLE_DEVICES')):
        raise RuntimeError('benchmark requires one gpuq GPU')
    out.mkdir(parents=True)
    start = time.perf_counter()
    torch.manual_seed(20261222)
    system = system_message(archive)
    manifest = validate(model_root)
    device = 'cpu' if cpu else 'cuda:0'
    if cpu:
        pixels,question = example(sympl_root)
        jobs = [(dict(uid='demo',turn=0,perm=[0,1]),prompt(question,['left','right']),[rgb(pixels)])]
    else:
        jobs = list(load_jobs(scope,folder,dataset,native))
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    import transformers
    source = {name:sha(Path(__file__).with_name(name)) for name in ('v4_s3d_direct.py','v4_s3d_specialist.py')}
    protocol = dict(plan=None if cpu else PLAN,source=source,model=manifest,host=socket.gethostname(),
           gpuq=os.getenv('GPUQ_JOB_ID'),device=device,n=len(jobs),dataset=dataset,native=native,
           batch=BATCH,backend=verify_backend(transformers),transformers=transformers.__version__,torch=torch.__version__,attention='sdpa',
           max_new_tokens=128 if short_demo else PARAMS['max_new_tokens'],evidence_verified=False)
    pin = write(out/'protocol.json',protocol)
    proc = AutoProcessor.from_pretrained(model_root,padding_side='left',use_fast=True,local_files_only=True)
    net,info = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_root,
        torch_dtype=torch.float32 if cpu else torch.bfloat16,device_map=device,
        attn_implementation='sdpa',local_files_only=True,use_safetensors=True,output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise ValueError(str(info)[:350])
    net.eval()
    init = time.perf_counter()-start
    print('model ready',init,len(jobs),flush=True)
    with (out/'replies.jsonl').open('x') as f:
        for j in range(0,len(jobs),BATCH):
            tick = time.perf_counter()
            batch = jobs[j:j+BATCH]
            if not cpu:
                batch = [(job,text,[rgb(checked(ASSETS/a['image'],a['image_sha256'])) for a in views])
                         for job,text,views in batch]
            generated = generation(net,proc,system,batch,short_demo)
            elapsed = time.perf_counter()-tick
            for (job,_,_),(text,n) in zip(batch,generated,strict=True):
                row = dict(job=job,reply=text,tokens=n,batch_start=j,batch_seconds=elapsed)
                f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
            f.flush()
            if j%90==0:
                print('jobs',j+len(batch),len(jobs),round(time.perf_counter()-start,2),flush=True)
    print(write(out/'seal.json',dict(protocol=pin,init=init,total=time.perf_counter()-start,
                                      replies=sha(out/'replies.jsonl'))))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('model_root',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('out',type=Path)
    sub = parser.add_subparsers(dest='mode',required=True)
    demo = sub.add_parser('demo')
    demo.add_argument('sympl_root',type=Path)
    demo.add_argument('--full',action='store_true',help='use the full benchmark token cap for this one example')
    bench = sub.add_parser('benchmark')
    bench.add_argument('scope',type=Path)
    bench.add_argument('folder',type=Path)
    bench.add_argument('dataset',choices=tuple(EXPECTED))
    bench.add_argument('--native',action='store_true')
    opts = vars(parser.parse_args())
    opts.pop('mode')
    execute(**opts)
