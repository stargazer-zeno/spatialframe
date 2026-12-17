"""Collect S3 blind cyclic expert matrices. Run with prepare on CPU, then forward in gpuq.

Inputs are the pinned S1 public geometry and S2 release, outputs are immutable PNGs,
public intervention metadata and per-model rotation matrices under the supplied NAS run.
"""
import argparse
import copy
import json
import math
import os
import random
import socket
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from mirrorframe.spatial_grammar_v3 import parse_spatial_query
from mirrorframe.up_sympl_layout import Layout, render_layout
from v3_s1_baselines import save_image, score_rotations
from v3_s1_extract_and_baseline import checked, save_new
from v3_s1_recount import file_hash
from v3_s2_build_corpus import Inputs, disjoint

ROOT = Path('/root/nas/spatialframe_tasks/symguard-v3')
S2 = ROOT/'artifacts/runs/v3_s2_20261216T115733Z_pengxingchen-91'
REPORT = ROOT/'reports/v3_s2_oof_dual_stream'
S2_HASH = '6fb2ab34639d6b12469ebe025f7037f383e8288c78751ad4c2020a5e79626253'
INVALID = {'missing_entity','multi_instance_ambiguous','unsupported_predicate'}
BUCKETS = [('orientation_on_the_left',), ('orientation_in_front_of',),
           ('orientation_viewpoint','multi_object_facing','multi_object_same_direction','multi_object_parallel')]
KINDS = ('azimuth_45','azimuth_90','azimuth_135','azimuth_180','depth_swap','wrong_box','remove')


def sealed():
    return json.loads(checked(REPORT/'seal.json', S2_HASH))


def modified(row, frame, kind):
    cache = copy.deepcopy(frame)
    spec = parse_spatial_query(row)
    det, objs = cache['detections'], cache['objects']
    indices = [det[name][0] for name in spec.target_entities]
    if spec.target_entities == (spec.ref_entity,):
        indices = [det[spec.ref_entity][1]]
    if spec.ref_entity in det:
        indices.append(det[spec.ref_entity][0])
    indices = list(dict.fromkeys(indices))
    if kind.startswith('azimuth_'):
        degrees = int(kind.split('_')[1])
        for obj in objs:
            for group,key,delta,period in [('oa','azimuth_deg',degrees,360),('oa','mu_oa',math.radians(degrees),math.tau),
                                           ('fusion','mu_fuse',math.radians(degrees),math.tau)]:
                if obj.get(group,{}).get(key) is not None:
                    obj[group][key]=(obj[group][key]+delta)%period
    elif kind=='depth_swap':
        if len(indices)<2:
            return cache,False,'insufficient distinct queried objects'
        a,b = [objs[i] for i in indices[:2]]
        za,zb = a['p'][2],b['p'][2]
        if min(za,zb)<=0 or za==zb:
            return cache,False,'equal or invalid depth'
        for obj,scale in [(a,zb/za),(b,za/zb)]:
            obj['p']=[x*scale for x in obj['p']]
    elif kind=='wrong_box':
        i=indices[0]
        box=np.array(objs[i]['box'])
        center=(box[:2]+box[2:])/2
        choices=[j for j in range(len(objs)) if j!=i and objs[j]['box']!=objs[i]['box']]
        if choices:
            def rank(j):
                other=np.array(objs[j]['box'])
                return disjoint(box,other),np.linalg.norm((other[:2]+other[2:])/2-center),-j
            j=max(choices,key=rank)
            objs[i]=copy.deepcopy(objs[j])
            return cache,True,f'detection {i} replaced by {j}'
        size=np.asarray(cache['size'])
        new_center=np.where(center<size/2,.8,.2)*size
        offset=new_center-center
        objs[i]['box']=np.clip(box+np.tile(offset,2),0,np.tile(size,2)).tolist()
        x,y,z=objs[i]['p']
        objs[i]['p']=[x+offset[0]*z/cache['f_px'],y-offset[1]*z/cache['f_px'],z]
        return cache,True,'virtual diagonal box'
    return cache,True,kind


def prepare(run):
    inp=Inputs()
    evaluation=json.loads(checked(S2/'eval.json',sealed()['files']['eval.json']))
    clean={r['parent']:r for r in evaluation if r['kind']=='clean'}
    rng=random.Random(20261125)
    pools=[]
    for bucket in BUCKETS:
        pool=sorted((r for r in inp.eval if r['benchmark']=='3DSRBench' and r['subset'] in bucket
                     and clean[r['id']]['proposal'] is not None and not INVALID.intersection(clean[r['id']]['flags'])),
                    key=lambda r:r['id'])
        rng.shuffle(pool)
        pools.append(pool)
    sample=[r for p in pools for r in p[:100]]
    spare=[r for p in pools for r in p[100:]]
    rng.shuffle(spare)
    sample+=spare[:300-len(sample)]
    if len(sample)!=300:
        raise ValueError('insufficient eligible population')
    dest=run/'blind'
    dest.mkdir(parents=True,exist_ok=False)
    (run/'canvas').mkdir()
    rows=[]
    for r in sample:
        uid=r['id']
        frame=inp.geometry(r)
        original=clean[uid]
        for kind in KINDS:
            if kind=='remove':
                views=[Layout(Image.new('RGB',(512,512),color),'Observation unavailable.',tuple(r['options']),0.,('missing_entity',),None)
                       for color in ('#14181F','black')]
                applicable,detail=True,'empty observation'
            else:
                cache,applicable,detail=modified(r,frame,kind)
                views=[render_layout(r,[cache],mode) for mode in ('UP-SymPL','SymPL-Det')]
            up,det=views
            item=dict(original,id=uid+'-'+kind,kind=kind,subset=r['subset'],applicable=applicable,detail=detail,
                      proposal=up.geometric_index,proposal_changed=up.geometric_index!=original['proposal'],
                      margin=up.m_proj,flags=up.flags,hint=up.question,det_question=det.question,det_options=det.options)
            for key,view in [('canvas',up),('det',det)]:
                path=Path('canvas')/(item['id']+'_'+key+'.png')
                item[key]=str(path)
                item[key+'_sha256']=save_image(run/path,view.image)
            rows.append(item)
    save_new(dest/'faults.json',rows)
    save_new(dest/'sample.json',dict(seed=20261125,buckets=BUCKETS,eligible=[len(p) for p in pools],
             ids=[r['id'] for r in sample],subsets=Counter(r['subset'] for r in sample),
             faults_sha256=file_hash(dest/'faults.json'),heldout_gold_opened=False))


def write_scores(path,rows,score):
    partial=path.with_suffix('.partial')
    with partial.open('x') as stream:
        for n,row in enumerate(rows,1):
            stream.write(json.dumps(dict(id=row['id'],**score(row)),allow_nan=False)+'\n')
            if n%500==0:
                print(path.name,n,flush=True)
    partial.rename(path)
    save_new(path.with_suffix('.receipt.json'),dict(count=len(rows),sha256=file_hash(path),
             job=os.environ['GPUQ_JOB_ID'],host=socket.gethostname()))


def forward(run):
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from v3_s2_train_and_forward import MODELS, collect, images, restore_fp32
    if not os.environ.get('GPUQ_JOB_ID') or torch.cuda.device_count()!=1 or torch.cuda.mem_get_info()[0]<18*2**30:
        raise RuntimeError('one gpuq GPU with 18 GiB free required')
    torch.set_num_threads(3)
    seal=sealed()
    checked(ROOT/'reports/v3_s0_readiness/seal.json','f3523f79fe9923fa4a4eb22bb77c32d0397fab2ec0dbd0341e775a133ef33435')
    checked(ROOT/'reports/v3_s1_up_sympl/blind_seal.json','267af15aa481f84da648b042fe043ff81d7b418cd1df4bf2959aa18413a01b45')
    train=json.loads(checked(S2/'train_release.json',seal['files']['train_release.json']))
    dest=run/'blind'
    sample=json.loads((dest/'sample.json').read_bytes())
    faults=json.loads(checked(dest/'faults.json',sample['faults_sha256']))
    dev=json.loads(checked(S2/'eval.json',seal['files']['eval.json']))
    # Rigid body layout is independent of local candidate/side/fused yaw (S1 body_layout).
    # Removed dev observations require their own symbol-only forward.
    remove=[r for r in dev if r['kind']=='remove']
    for name,seeds in MODELS.items():
        path=Path('/root/nas/model')/name
        weights=S2/'weights'/name
        for seed in seeds:
            tag='seed_'+str(seed)
            receipt=seal['adapters'][name+'/'+tag]
            meta=json.loads(checked(weights/tag/'receipt.json',receipt['receipt']))
            if file_hash(weights/tag/'adapter_model.safetensors')!=receipt['weights']:
                raise ValueError('adapter hash')
            checked(weights/tag/'adapter_config.json',meta['files']['adapter_config.json'])
        for key,value in meta['identity']['base'].items():
            if file_hash(path/key)!=value:
                raise ValueError('base mismatch: '+key)
        proc=AutoProcessor.from_pretrained(path,local_files_only=True)
        proc.tokenizer.padding_side='left'
        proc.image_processor.max_pixels=262144
        proc.image_processor.size['longest_edge']=262144
        net=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,local_files_only=True,
                                                       device_map={'':0},attn_implementation='sdpa').eval()
        def direct(r):
            scene,_=images(S2,r)
            return score_rotations(net,proc,[scene],r['question'],r['options'])
        def det(r):
            if r['kind']=='remove':
                im=Image.new('RGB',(512,512),'black')
                return score_rotations(net,proc,[im],'Observation unavailable.',r['options'])
            import io
            im=Image.open(io.BytesIO(checked(run/r['det'],r['det_sha256']))).convert('RGB')
            return score_rotations(net,proc,[im],r['det_question'],r['det_options'])
        write_scores(dest/('train_direct_'+name+'.jsonl'),train,direct)
        write_scores(dest/('fault_det_'+name+'.jsonl'),faults+remove,det)
        proc.image_processor.max_pixels=200704
        proc.image_processor.size['longest_edge']=200704
        for seed in seeds:
            tag='seed_'+str(seed)
            adapter=PeftModel.from_pretrained(net,weights/tag)
            restore_fp32(adapter,'default',weights/tag)
            collect(run,dest/(name+'_'+tag+'.jsonl'),adapter.eval(),proc,faults,
                    dict(adapter=seal['adapters'][name+'/'+tag],faults=sample['faults_sha256']))
            net=adapter.unload()
            del adapter
        del net
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','forward'])
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    (prepare if args.mode=='prepare' else forward)(args.run)
