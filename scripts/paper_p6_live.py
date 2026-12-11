"""Measure the P6c uncached dev pipeline on one allowed GPU.

Usage: RUN SEED [--attempt NAME] [--gpu-index 1|2]. Reload frozen weights once; each arm/item gets
a fresh receipt directory and physical forwards. Archive any interrupted attempt.
paper_p6_resume calls profile with a registered offset for question-level recovery.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
import threading
import time
import numpy as np
from PIL import Image
from mirrorframe.io import sha256
from native_answer_rl import forward,native_tool
from eval_native_tool_val import bounds
from native_semantic_evidence import text_body
from paper_p1_direct import INPUT
from paper_p3a_policy import encoder,matrix,utilities,action,KS
from paper_p4_chain import arm_answers,gate
from paper_p4_sft import idle
from paper_p5_final_run import ROOT
from paper_p5_sources import load,store
from score_native_gain_gate import rotations


def observe(item,folder,tool,locator,cfg):
    key=item['id']
    api=tool.repair.TransportApi(cfg,folder)
    store(folder/'protocol.json',dict(model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL']))
    costs=dict(detector_s=0.,pose_s=0.,locator_s=0.)
    if item['route']=='animal':
        observation=tool.repair.tool(api,item)
    elif item['route']=='face_pixel_api':
        observation=tool.human.process(api,item,folder,{})
    elif item['route']=='limb_v3':
        kind=item['part']
        with Image.open(item['image']) as im:
            im=im.convert('RGB')
            rec=locator.candidates(im,kind,'hip' if kind in ('foot','leg','ankle','knee') else 'shoulder')
            p=folder/'human_candidates'/(key+'.json')
            sheet=p.with_suffix('.jpg')
            sheet.parent.mkdir(parents=True)
            tool.contact_sheet(im,rec,sheet)
        costs.update(locator_s=rec['seconds'],pose_s=sum(v['seconds'] for v in rec['calls'] if v['tool']=='pose'),
                     detector_s=sum(v['seconds'] for v in rec['calls'] if v['tool'].startswith('detect_')))
        store(p,dict(status='complete',image_sha256=item['image_sha256'],public_question=item['question'],
                     sheet=str(sheet),sheet_sha256=sha256(sheet),record=rec))
        if rec['candidates']:
            observation=tool.human.process(api,item,folder,{str(p):sha256(p)})
            if observation.get('view',{}).get('fallback'):
                observation.update(status='unavailable',failure='render_fallback')
        else:observation=dict(status='unavailable',failure='no_detector_candidates')
    else:observation=dict(status='unavailable',failure='unsupported_referent')
    record=folder/'results'/(key+'.json')
    store(record,dict(id=key,observation=observation))
    marked=box=None
    if observation['status']=='ok':
        marked=observation['image']
        with Image.open(item['image']) as im:
            box=bounds(item,observation,folder,im.size)
    enriched=dict(item,observation=marked,crop=box,marked_sha256=observation.get('proposed_image_sha256') if marked else None,
                  source_group=key,tool_record=str(record),tool_record_sha256=sha256(record))
    return enriched,costs


def feet(item,folder,p,cfg):
    if not p.eligible(item):return None
    p.HISTORY=folder
    dest=folder/'blind_pose'
    box,status,files=p.history_box(item,item['image_sha256'],cfg,dest)
    row=dict(item,question_sha256=p.core.digest(item['question']),target_request=True,target_status=status,tool_files=files,box=box)
    obs=None
    if box is not None:
        row['transport']=p.transport_image(item['image'],dest/'transport')[0]
        row['transport_sha256']=sha256(row['transport'])
        obs=p.ground(row,cfg,p.core.Api(cfg,dest))
    return p.feature(row,obs)


def usage(folder):
    totals=dict(attempts=0,prompt_tokens=0,completion_tokens=0,usage_receipts=0,api_seconds=0.)
    for path in folder.rglob('*_attempts/*.json'):
        rec=load(path)
        totals['attempts']+=1
        totals['api_seconds']+=rec.get('seconds',0.)
        u=(rec.get('raw') or {}).get('usage')
        if u:
            totals['usage_receipts']+=1
            for k in ('prompt_tokens','completion_tokens'):
                totals[k]+=u.get(k,0)
    return totals


def balanced_action(item, features, vocab, trained, gains, cfg, point):
    query=[(item['question'],item['options'],features)]
    sim=matrix(query,vocab)@trained.T
    ix=np.argsort(-sim,axis=1,kind='stable')[:,:max(KS)]
    u=utilities(ix,np.take_along_axis(sim,ix,axis=1),gains,cfg['k'])
    return bool(action(cfg['points'][point],u,np.array([features]))[0]),u[0]


def profile(run,seed,attempt,gpu_index=None,*,segment_dir=None,first_index=0,amendment=None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText,AutoProcessor
    sys.path.append(str(ROOT.parent/'visual-agent-rl-v1/scripts'))
    import animal_pose_development as pose
    plan=load(run/'protocol.json')
    ids=run/'profile_ids.json'
    assert seed in plan['seeds'] and sha256(ids)==plan['sample'] and sha256(INPUT/'dev.json')==plan['dev']
    keyset=('id','image','image_sha256','question','options','category','route','part')
    public={r['id']:{k:r[k] for k in keyset} for r in load(INPUT/'dev.json')}
    assets=load(run/'source_freeze.json')['assets']
    def asset(suffix):
        p,=[Path(name) for name in assets if name.endswith(suffix) and 'p4_9b_' not in name]
        if sha256(p)!=assets[str(p)]:raise ValueError(str(p))
        return p
    routecfg=load(asset('paper_p3a_routing/protocol.json'))['configs'][str(seed)]
    with gzip.open(asset('/policy_bank.json.gz')) as f:bank=json.load(f)[str(seed)]
    vocab=encoder([{'question':r[0]} for r in bank['features']])
    trained=matrix(bank['features'],vocab)
    gains=np.array(bank['gains'])
    policy=gate.Policy.from_dict(load(asset(f'/{seed}/policy.json')))
    adapter=asset(f'/{seed}/adapter/adapter_model.safetensors')
    base=Path('/root/nas/model/Qwen3.5-4B')
    assert sha256(base/'.spatialframe-download.json')==assets[str(base/'.spatialframe-download.json')]
    gpu,_=idle(gpu_index)
    if segment_dir is None and (first_index or amendment):
        raise ValueError('A partial run requires a registered segment directory')
    out=segment_dir if segment_dir is not None else run/'live'/str(seed)/attempt
    out.mkdir(parents=True)
    start=time.perf_counter()
    proc=AutoProcessor.from_pretrained(base,local_files_only=True)
    proc.image_processor.max_pixels=proc.image_processor.size['longest_edge']=262144
    model=PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(base,dtype=torch.bfloat16,
            device_map={'':0},attn_implementation='sdpa',local_files_only=True),adapter.parent).eval()
    tool=native_tool()
    resource=load(ROOT.parent/'visual-agent-rl-v1'/tool.RESOURCE)
    assert sha256(resource['pose']['path'])==resource['pose']['sha256']
    locator=tool.CandidateLocator(resource['grounding'],resource['pose']['path'],device='cuda:0')
    cfg=pose.pilot.checked_config()
    tokens=dict(visual=0,text=0)
    def count(module,args,kwargs):
        grid=kwargs['image_grid_thw'].detach().cpu().numpy()
        visual=int(np.prod(grid,axis=1).sum()//proc.image_processor.merge_size**2)
        tokens['visual']+=visual
        tokens['text']+=int(kwargs['input_ids'].numel())-visual
    model.register_forward_pre_hook(count,with_kwargs=True)
    binding=dict(protocol=sha256(run/'protocol.json'),worker=sha256(Path(__file__)),gpu=gpu,
             startup_seconds=time.perf_counter()-start,seed=seed,adapter=sha256(adapter),sample=sha256(ids))
    if segment_dir is not None:
        binding.update(first_index=first_index,amendment=amendment)
    store(out/'binding.json',binding)
    arms=plan['p6c']['arms']
    with torch.inference_mode(),(out/'measurements.jsonl').open('x',buffering=1) as stream:
        for index,key in enumerate(load(ids)[first_index:],start=first_index):
            item=public[key]
            for arm in (arms[index%3:]+arms[:index%3]):
                folder=out/arm/key
                folder.mkdir(parents=True)
                tokens.update(visual=0,text=0)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                gpu_mem=[]
                stop=threading.Event()
                def monitor():
                    while not stop.is_set():
                        free,total=torch.cuda.mem_get_info()
                        gpu_mem.append(total-free)
                        stop.wait(.05)
                sampler=threading.Thread(target=monitor,daemon=True)
                sampler.start()
                started=time.perf_counter()
                try:
                    logits=[forward(model,proc,dict(item,options=opts)).tolist() for _,_,opts in rotations(item['options'])]
                    d=gate.rotations(logits)
                    raw=gate.public_raw_choice(d,[text_body(o) for o in item['options']])
                    request=arm=='Always-Call'
                    if arm=='Balanced-Pareto':
                        request,_=balanced_action(item,d.features,vocab,trained,gains,routecfg,plan['p6c']['router'])
                    costs=dict(detector_s=0.,pose_s=0.,locator_s=0.)
                    prediction=raw
                    if request:
                        it,costs=observe(item,folder,tool,locator,cfg)
                        ev=feet(it,folder,pose,cfg)
                        marked=[forward(model,proc,dict(it,image=it['observation'],options=o)).tolist()
                                for _,_,o in rotations(it['options'])] if it['observation'] else logits
                        pred,_,_=arm_answers(it,dict(scores=dict(raw=logits,marked=marked)),policy,ev)
                        prediction=pred['Always-Call'][0]
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-started
                finally:
                    stop.set();sampler.join()
                stream.write(json.dumps(dict(id=key,arm=arm,call=request,prediction=int(prediction),wall_seconds=elapsed,
                    cuda_peak_allocated=torch.cuda.max_memory_allocated(),cuda_peak_reserved=torch.cuda.max_memory_reserved(),
                    device_peak_sampled=max(gpu_mem,default=None),visual_tokens=tokens['visual'],text_tokens=tokens['text'],
                    **costs,**usage(folder)))+'\n')
            if segment_dir is not None:
                stream.flush()
                os.fsync(stream.fileno())
    seal_name='segment_complete.json' if segment_dir is not None else 'seal.json'
    store(out/seal_name,dict(rows=sha256(out/'measurements.jsonl'),binding=sha256(out/'binding.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('seed',type=int)
    parser.add_argument('--attempt',default='first')
    parser.add_argument('--gpu-index',choices=('1','2'),help='require this permitted board to be idle')
    args=parser.parse_args()
    profile(args.run.resolve(),args.seed,args.attempt,args.gpu_index)
