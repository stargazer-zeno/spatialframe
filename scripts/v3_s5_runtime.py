"""S5 GPU residency checks for the measure command. Read local checkpoint
tensor headers and frozen weight receipts, and record physical device capacity
in the supplied NAS run before allocating model weights.
"""
import io
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess

import torch

from v3_s1_extract_and_baseline import checked, save_new

PROJECT = Path('/root/nas/spatialframe_tasks/symguard-v3')
MODEL = Path('/root/nas/model')
BASE = 'Qwen3.5-4B'
SELECTOR = 'Qwen3.5-9B'
S3_HASH = 'c5daddede385a5b980623d17868a5f83f80b3e1a7f0ecd9e540855fd1c8c57e7'


def bf16_bytes(folder):
    """Count unique stored tensors at two bytes/element, even for fp32 buffers."""
    index = json.loads((folder/'model.safetensors.index.json').read_bytes())['weight_map']
    tensors = {}
    for name in sorted(set(index.values())):
        with (folder/name).open('rb') as f:
            header = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
        for key, value in header.items():
            if key != '__metadata__':
                if index[key] != name or key in tensors:
                    raise ValueError('invalid tensor index')
                tensors[key] = math.prod(value['shape']) * 2
    if tensors.keys() != index.keys():
        raise ValueError('incomplete tensor inventory')
    return sum(tensors.values())


def frozen():
    from v3_s3_gpu_prep import S2, sealed
    seal = json.loads(checked(PROJECT/'reports/v3_s3_symguard_rl/seal.json', S3_HASH))
    base = Path(seal['run'])
    prefix = 'policies/Qwen3.5-4B/20261125/'
    names = ['selection.json', *(f'{fold}_SymGuard-RL-{point}.pt'
             for fold in (-1,0,1) for point in ('High','Balanced'))]
    receipts, loaded = {}, {}
    for name in names:
        sha = seal['files'][prefix+name]
        data = checked(base/prefix/name, sha)
        loaded[name] = (torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
                        if name.endswith('.pt') else json.loads(data))
        receipts[name] = sha
    key = BASE+'/seed_20261125'
    adapter = S2/'weights'/key
    proof = sealed()['adapters'][key]
    meta = json.loads(checked(adapter/'receipt.json', proof['receipt']))
    for name in ('adapter_model.safetensors','adapter_config.json'):
        sha = meta['files'][name]
        checked(adapter/name, sha)
        receipts[name] = sha
    if receipts['adapter_model.safetensors'] != proof['weights']:
        raise ValueError('adapter identity')
    return receipts, loaded, adapter


def measure(run):
    if not os.environ.get('GPUQ_JOB_ID') or torch.cuda.device_count() != 1:
        raise RuntimeError('requires one gpuq-assigned device')
    free, total = torch.cuda.mem_get_info()
    weights = {name: bf16_bytes(MODEL/name) for name in (BASE, SELECTOR)}
    receipts, policies, adapter = frozen()
    inventory = dict(job=os.environ['GPUQ_JOB_ID'], host=socket.gethostname(),
                     device=os.environ['CUDA_VISIBLE_DEVICES'], gpu=torch.cuda.get_device_name(),
                     total_mib=total/2**20, free_mib=free/2**20, bf16_weight_bytes=weights,
                     lower_bound_mib=sum(weights.values())/2**20, frozen_sha256=receipts,
                     hardware_query=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
                     '--query-gpu=name,uuid,memory.total,memory.free,driver_version','--format=csv'],text=True))
    save_new(run/'capacity.json', inventory)
    if sum(weights.values()) >= total:
        raise RuntimeError('4B base and frozen 9B LocalSelector alone exceed physical VRAM; see capacity.json')
    if not 23*2**30 <= total <= 25*2**30 or free < 18432*2**20:
        raise RuntimeError('device does not satisfy the 24 GiB single-card protocol')
    memory_log = run/'physical_memory_mib.csv'
    with memory_log.open('x') as stream:
        monitor = subprocess.Popen(['nvidia-smi','-i',inventory['device'],'--query-gpu=memory.used',
                                    '--format=csv,noheader,nounits','-lms','20'], stdout=stream)
        try:
            run_trials(run, inventory, policies, adapter)
        finally:
            monitor.terminate()
            monitor.wait()
    readings = [int(v) for v in memory_log.read_text().splitlines() if v.strip()]
    inventory.update(peak_vram_mib=max(readings), peak_method='nvidia-smi device memory.used sampled at 20 ms',
                     allocator_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    save_new(run/'device.json', inventory)


class Resident:
    def __init__(self, policies, adapter):
        import numpy as np
        from transformers import AutoProcessor
        from peft import PeftModel
        from mirrorframe.local_selector_v2 import Selector
        from mirrorframe.symguard_rl_v3 import Policy
        from v3_s1_perception import stack
        from v2_r3_train import restore_fp32
        self.models = stack()
        self.selector = Selector(MODEL/SELECTOR)
        reader = Selector(MODEL/BASE)
        self.base_proc = reader.proc
        self.dual_proc = AutoProcessor.from_pretrained(MODEL/BASE, local_files_only=True)
        self.dual_proc.tokenizer.padding_side = 'left'
        self.dual_proc.image_processor.max_pixels = 200704
        self.dual_proc.image_processor.size['longest_edge'] = 200704
        self.net = PeftModel.from_pretrained(reader.model, adapter, adapter_name='dual').eval()
        restore_fp32(self.net, 'dual', adapter)
        self.points = {}
        for name in ('SymGuard-RL-High','SymGuard-RL-Balanced'):
            _, tau, _, bias = policies['selection.json']['-1']['points'][name]
            state = policies['-1_'+name+'.pt']
            shapes = {key:np.empty((0,state[param].shape[1])) for key,param in
                      zip(('pre','post1','post2'),('route.0.weight','heads.0.0.weight','heads.1.0.weight'))}
            policy = Policy(shapes).eval()
            policy.load_state_dict(state)
            self.points[name] = policy,tau,bias

    def rgb(self,row):
        from v3_s1_baselines import rgb
        return [rgb(asset) for asset in [row,*row['extra_images']]]

    def base(self,images,question,options):
        from v3_s1_baselines import score_rotations
        with self.net.disable_adapter():
            return score_rotations(self.net,self.base_proc,images,question,options)

    def direct(self,row,images):
        from mirrorframe.symguard_rl_v3 import pre_observation
        raw = self.base(images,row['question'],row['options'])['probabilities']
        order,_,winner,*_ = pre_observation(row,raw,4)
        return raw,int(order[winner])

    def det(self,canvas):
        return self.base([canvas.image],canvas.question,canvas.options)['prediction']

    def route(self,row,raw,arm):
        from mirrorframe.symguard_rl_v3 import pre_observation
        net,tau,bias = self.points[arm.removesuffix('-NoEarlyExit')]
        order,prob,y,unanimous,ctx,pre = pre_observation(row,raw,4)
        scores = net.route(torch.tensor(pre,dtype=torch.float32))-torch.tensor([0.,.25*bias,bias])
        return int(scores.argmax()), (net,tau,order,prob,y,unanimous,ctx), int(order[y])

    def observe2(self,row,images):
        import numpy as np
        import re
        from mirrorframe.animal_pose_local import annotate_candidates
        from mirrorframe.local_selector_v2 import view
        from mirrorframe.spatial_grammar_v3 import parse_spatial_query
        from v2_r2_collect import geometry,nms,target_part
        from v3_s1_perception import ANCHORS, ANIMAL, pose_category
        spec = parse_spatial_query(row)
        locator,animal = self.models[2:]
        frames = []
        for image in images:
            objects,det,legacy = [],{},{}
            if row['benchmark'].startswith(('MirrorQA','P5')):
                part = target_part(dict(row,part=next(iter(spec.target_entities),'body part')))
                words = set(re.findall(r'[a-z]+',row['question'].lower()))
                category = 'animal' if (words & ANIMAL or re.search(r'paw|hoof|hoov|antler|horn|claw',row['question'],re.I)) else 'human'
                rec = geometry(locator,animal,image,category,part)
                objects = rec['owners']
                annotate_candidates(rec['candidates'],part,objects)
                candidates = nms(rec['candidates'],*image.size,limit=8)
                crops = [view(image,objects[c['owner_index']]['box'],c['box']) for c in candidates]
                scores = self.selector.score(image,row['question'],crops)
                legacy[row['id']] = dict(owners=list(range(len(objects))),candidates=candidates,scores=scores)
            else:
                terms = ANCHORS if spec.frame=='F_XVIEW' else (spec.ref_entity,*spec.target_entities)
                indices = {}
                for term in sorted({t for t in terms if t and t not in ('camera','image centerline')}):
                    det[term] = []
                    for obj in nms(locator.detect(image,term+'.'),*image.size):
                        box = tuple(obj['box'])
                        if box not in indices:
                            indices[box] = len(objects)
                            objects.append(obj)
                        det[term].append(indices[box])
            for obj in objects:
                category = pose_category(obj['label'])
                if obj.get('raw_pose') or category=='human':
                    if not obj.get('raw_pose'):
                        pts,scores = locator.pose(np.asarray(image)[:,:,::-1].copy(),bboxes=[obj['box']])
                        obj['raw_pose'] = dict(points=pts[0].tolist(),scores=scores[0].tolist())
                elif category=='animal' and not obj.get('landmarks'):
                    obj['landmarks'] = animal.landmarks(image,obj['box'])
            frames.append(dict(size=image.size,objects=objects,detections=det,legacy=legacy))
        return frames

    def observe3(self,row,images,frames):
        from v3_s1_perception import object_observation
        result = []
        for im,frame in zip(images,frames):
            depth = self.models[0](im,[])
            objs,idx = [],{}
            for i,owner in enumerate(frame['objects']):
                obj = object_observation(im,depth['depth'],depth['f_px'],owner,self.models)
                if obj is not None:
                    idx[i] = len(objs)
                    objs.append(obj)
            det = {k:[idx[i] for i in ids if i in idx] for k,ids in frame['detections'].items()}
            legacy = {k:dict(v,owners=[idx.get(i) for i in v['owners']]) for k,v in frame['legacy'].items()}
            result.append(dict(frame,objects=objs,detections=det,legacy=legacy,f_px=depth['f_px']))
        return result

    def render(self,row,frames,mode):
        from mirrorframe.up_sympl_layout import render_layout
        return render_layout(row,frames,mode)

    def dual(self,row,images,canvas):
        from PIL import Image
        from v3_s2_train_and_forward import prompt,batch_logits,tokens
        scene = images[0]
        if len(images)>1:
            h = min(448,max(im.height for im in images))
            tiles = [im.resize((max(1,round(h*im.width/im.height)),h),Image.Resampling.LANCZOS) for im in images]
            scene = Image.new('RGB',(sum(im.width for im in tiles),h))
            x = 0
            for tile in tiles:
                scene.paste(tile,(x,0))
                x += tile.width
        layout = canvas.image.resize((384,384),Image.Resampling.LANCZOS)
        meta = dict(row,proposal=canvas.geometric_index,margin=canvas.m_proj,flags=canvas.flags,hint=canvas.question)
        n = len(row['options'])
        msgs = [[dict(role='user',content=[dict(type='image',image=scene),dict(type='image',image=layout),
                dict(type='text',text=prompt(meta,k))])] for k in range(n)]
        return batch_logits(self.net,self.dual_proc,msgs)[:,tokens(self.dual_proc,n)].tolist()

    def exit_slot(self,row,canvas,context):
        from mirrorframe.symguard_rl_v3 import short_circuit
        _,tau,order,raw,*_ = context
        g = canvas.geometric_index
        geo = (int(order.argsort()[g]) if g is not None else None,canvas.m_proj,canvas.flags)
        slot = short_circuit(raw,geo,row['frame'],tau)
        return None if slot is None else int(order[slot])

    def answer(self,row,geom,context,tier,logits=None):
        from mirrorframe.symguard_rl_v3 import mask,post_observation,cyclic
        net,tau,order,raw,y,unanimous,ctx = context
        g,m,flags = geom
        geom = (int(order.argsort()[g]) if g is not None else None,m,flags)
        d1,d2 = (None,None) if logits is None else [cyclic(logits,t).mean(0)[order] for t in (1.,2.5)]
        active = mask(raw,d1,geom,row['frame'],tier,tau,unanimous)
        post = post_observation(raw,y,ctx,geom,tier,tau,d1,d2)
        scores = net.heads[tier-1](torch.tensor(post,dtype=torch.float32)).flatten()
        return int(order[int(scores.masked_fill(~torch.tensor(active),-1e9).argmax())])

    def answer2(self,row,frames,ctx):
        from mirrorframe.symguard_rl_v3 import kinematic_2d_operator
        # Geometry consumers expect x,y,confidence even for raw RTMW outputs.
        for frame in frames:
            for obj in frame['objects']:
                if obj.get('raw_pose'):
                    raw = obj['raw_pose']
                    obj['landmarks'] = [[*p,s] for p,s in zip(raw['points'],raw['scores'])]
        return self.answer(row,kinematic_2d_operator(row,frames),ctx,1)

    def answer3(self,row,canvas,logits,ctx):
        return self.answer(row,(canvas.geometric_index,canvas.m_proj,canvas.flags),ctx,2,logits)


@torch.inference_mode()
def run_trials(run, inventory, policies, adapter):
    from v3_s5_latency_probe import ARMS, Clock, trial, sample_digest
    from v2_r6_latency_probe import gpu_contended
    manifest = json.loads((run/'sample.json').read_bytes())
    rows = manifest['rows']
    if len(rows)!=120 or sample_digest(rows)!=manifest['sample_sha256']:
        raise ValueError('sample identity')
    if gpu_contended():
        raise RuntimeError('shared device')
    runtime = Resident(policies, adapter)
    torch.cuda.synchronize()
    inventory['after_init_free_mib'] = torch.cuda.mem_get_info()[0]/2**20
    def execute(row,arm):
        return trial(runtime,row,arm,Clock(torch.cuda.synchronize))
    for row in rows[:2]:
        for arm in ARMS:
            execute(row,arm)
    # Force both geometry branches during smoke only; formal actions are always inferred.
    for frame in ('F_BODY','F_ALLO','F_XVIEW'):
        row = next(r for r in rows if r['frame']==frame)
        images = runtime.rgb(row)
        raw,_ = runtime.direct(row,images)
        _,ctx,_ = runtime.route(row,raw,ARMS[4])
        two = runtime.observe2(row,images)
        import copy
        runtime.answer2(row,copy.deepcopy(two),ctx)
        geom = runtime.observe3(row,images,two)
        runtime.det(runtime.render(row,geom,'SymPL-Det'))
        canvas = runtime.render(row,geom,'UP-SymPL')
        runtime.exit_slot(row,canvas,ctx)
        runtime.answer3(row,canvas,runtime.dual(row,images,canvas),ctx)
        torch.cuda.synchronize()
    other = inventory['total_mib'] - torch.cuda.mem_get_info()[0]/2**20 - torch.cuda.memory_reserved()/2**20
    def peak():
        return other + torch.cuda.max_memory_reserved()/2**20
    if peak() >= inventory['total_mib'] or gpu_contended():
        raise RuntimeError('smoke memory/occupancy failure')
    with (run/'trials.jsonl').open('x',buffering=1) as stream:
        for i,row in enumerate(rows):
            if gpu_contended():
                raise RuntimeError('contended trial block')
            for j in range(5):
                rec = execute(row,ARMS[(i+j)%5])
                stream.write(json.dumps(rec,allow_nan=False)+'\n')
    if gpu_contended():
        raise RuntimeError('contention at final trial')
    inventory['smoke_and_formal_allocator_bound_mib'] = peak()
