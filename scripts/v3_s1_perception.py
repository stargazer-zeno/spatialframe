"""Extract verified public S1 observations once per image hash on a gpuq-assigned GPU.

Called by the S1 runner with a frozen protocol and a fresh NAS run directory.
Writes lossless full depth, metric object posteriors and SHA-256 manifests.
"""
from collections import defaultdict
import io
import json
import os
import re
from pathlib import Path
import socket

import numpy as np
from PIL import Image
import torch

from mirrorframe.animal_pose_local import AnimalPose
from mirrorframe.depth_3d_local import Depth3DEstimator, project_box
from mirrorframe.orient_3d_local import Orient3DEstimator, fuse_pose_orientation
from mirrorframe.spatial_grammar_v3 import parse_spatial_query
from mirrorframe.tool_recovery_v5 import CandidateLocator, nms
from v3_s1_extract_and_baseline import ASSETS, checked, digest, inputs, save_new

OLD = Path('/root/nas/spatialframe_tasks/ag-agent-v2')
MODEL = Path('/root/nas/model')
ANCHORS = ('person','car','chair','table','sofa','bed','bicycle','tree','building','lamp','cabinet','door','monitor','dog')
HUMAN = set('person people man men woman women boy girl child children baby cyclist player athlete batter skier surfer skater skateboarder snowboarder rider chef worker pedestrian umpire catcher pitcher golfer runner'.split())
ANIMAL = set('dog cat bear horse cow sheep zebra elephant giraffe bird animal cattle deer panda wolf leopard tiger lion rhino rhinoceros elk rabbit fox goat monkey antelope yak puppy kitten pony donkey buffalo eagle duck chicken camel'.split())


def historical():
    bank = {}
    root = OLD/'artifacts/runs/v2_r2_20261213T150950Z_pengxingchen-91'
    seal = json.loads(checked(OLD/'reports/v2_r2_local_stack/seal.json',
                              'bb7ab5cc5a1c6c1553519a734ff66955b1065dc4ac61ec976e3c3f982a935072'))
    for split in ('dev','test','train'):
        name = split+'/observations.jsonl'
        for r in map(json.loads,checked(root/name,seal[name]).splitlines()):
            bank[r['image_sha256'],r['public_question']] = r
    path = OLD/'artifacts/runs/v2_r5_20261214T142336Z_pengxingchen-91/forward/observations.json'
    for r in json.loads(checked(path,'7d1e92d55baa5f58b2bf9c0b08a1d2d7cde665d4e0b6b54d466f85a4a4492178')):
        bank[r['image_sha256'],r['public_question']] = r
    return bank


def stack():
    from rtmlib import RTMPose
    if torch.cuda.device_count()!=1 or not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('requires exactly one gpuq-visible GPU')
    if torch.cuda.mem_get_info()[0] < 16*2**30:
        raise RuntimeError('insufficient free GPU memory')
    pose = next((MODEL/'rtmw_pose').glob('*.onnx'))
    locator = CandidateLocator(str(MODEL/'grounding-dino-tiny-a2bb814d'),str(pose),'cuda:0')
    locator.pose = RTMPose(str(pose),model_input_size=(192,256),to_openpose=False,backend='onnxruntime',device='cuda')
    if locator.pose.session.get_providers()[0]!='CUDAExecutionProvider':
        raise RuntimeError('RTMW CUDA provider unavailable')
    return (Depth3DEstimator(device='cuda'), Orient3DEstimator(device='cuda'),locator,
            AnimalPose(next((MODEL/'ap10k_animal_pose').glob('*.pth')),'cuda:0'))


def object_observation(image, depth, focal, owner, models):
    _, orient, locator, animal = models
    box = owner['box']
    obj = project_box(depth, focal, box)
    if obj is None:
        return None
    oa = orient(image.crop(box))
    posture = pose_observation(image,depth,focal,owner,obj,oa,locator,animal)
    if not np.isfinite(oa['sigma_theta_oa']):
        oa['sigma_theta_oa'] = None
    return dict(**obj,box=box,label=owner['label'],score=owner['score'],oa=oa,**posture)


def pose_category(label):
    phrase = re.split(r'\b(?:of|with|wearing|holding|behind|near|on|in|facing)\b',label.lower(),maxsplit=1)[0]
    words = re.findall(r'[a-z]+',phrase)
    if not words or set(words).intersection({'teddy','stuffed','toy','statue','mannequin','poster'}):
        return 'object'
    nouns = {words[-1],words[-1].removesuffix('s')}
    if nouns & HUMAN:
        return 'human'
    return 'animal' if nouns & ANIMAL else 'object'


def pose_observation(image,depth,focal,owner,obj,oa,locator,animal):
    box = owner['box']
    raw = owner.get('raw_pose')
    pts = owner.get('landmarks')
    category = 'animal' if pts else 'human' if raw else pose_category(owner['label'])
    if category=='animal':
        pts = pts or animal.landmarks(image,box)
        indices = (5,8,11,14)
    elif category=='human':
        if raw:
            points,scores = raw['points'],raw['scores']
        else:
            points,scores = locator.pose(np.asarray(image)[:,:,::-1].copy(),bboxes=[box])
            points,scores = points[0],scores[0]
        pts = [[float(x),float(y),float(s)] for (x,y),s in zip(points,scores)]
        indices = (5,6,11,12)
    joints = {}
    if pts:
        for joint,idx in zip(('left_shoulder','right_shoulder','left_hip','right_hip'), indices):
            x,y,s = pts[idx]
            u,v = round(x),round(y)
            if 0<=u<image.width and 0<=v<image.height and depth[v,u]>0:
                z = float(depth[v,u])
                joints[joint] = dict(x=(x-(image.width-1)/2)*z/focal,z=z,score=s)
    fusion = fuse_pose_orientation(oa,joints,category,obj['sigma_p'][2])
    if fusion['sigma_theta'] is not None and not np.isfinite(fusion['sigma_theta']):
        fusion['sigma_theta'] = None
    return dict(category=category,fusion=fusion,landmarks=pts,joints=joints)


def extract(run, report):
    proto = json.loads((report/'protocol.json').read_bytes())
    ids = set(json.loads(checked(report/'protocol_eval_v3.json',proto['ordered_manifest_sha256']))['ids'])
    from v3_s1_recount import pixels
    run.mkdir(parents=True,exist_ok=True)
    pixels(run,report)
    rgb = json.loads((run/'pixel_index.json').read_bytes())
    bank = historical()
    indexed, paths = defaultdict(list), {}
    for r in inputs(report.parent/'v3_s0_readiness'):
        if r['id'] in ids:
            for im in [r,*r['extra_images']]:
                paths[im['image_sha256']] = ASSETS/im['image']
                indexed[im['image_sha256']].append(r)
    if ids != {r['id'] for rows in indexed.values() for r in rows}:
        raise ValueError('incomplete image request')
    groups = defaultdict(list)
    for key in indexed:
        groups[rgb[key]].append(key)
    folder = run/'geometry'
    folder.mkdir()
    models = stack()
    receipts = {}
    save_new(run/'device.json', dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(),
             visible=os.environ['CUDA_VISIBLE_DEVICES'],job=os.environ.get('GPUQ_JOB_ID'),
             images=len(indexed), unique_rgb=len(groups), protocol=proto['ordered_manifest_sha256']))
    for i,(pixel,keys) in enumerate(sorted(groups.items()),1):
        key = min(keys)
        rows = {r['id']:r for alias in keys for r in indexed[alias]}.values()
        with Image.open(io.BytesIO(checked(paths[key],key))) as src:
            image = src.convert('RGB')
        depth = models[0](image,[])
        buffer = io.BytesIO()
        np.savez_compressed(buffer,depth=depth['depth'],f_px=depth['f_px'])
        dest = folder/key[:2]
        dest.mkdir(exist_ok=True)
        (dest/(key+'.npz')).write_bytes(buffer.getvalue())
        refs, owners, names, local = {}, {}, set(), {}
        for r in rows:
            if r['benchmark'].startswith(('MirrorQA','P5')):
                h = bank[r['image_sha256'],r['question']]
                indices = []
                for owner in h['owners']:
                    token = tuple(owner['box'])
                    owners[token] = owner
                    indices.append(token)
                local[r['id']] = (indices,h['candidates'],h['scores'])
            else:
                spec = parse_spatial_query(r)
                terms = ANCHORS if spec.frame=='F_XVIEW' else [spec.ref_entity,*spec.target_entities]
                names.update(n for n in terms if n and n not in ('camera','image centerline'))
        for name in sorted(names):
            det = nms(models[2].detect(image,name+'.'),*image.size)
            refs[name] = [tuple(o['box']) for o in det]
            for o in det:
                owners.setdefault(tuple(o['box']),o)
        objects, indices = [], {}
        for box,o in owners.items():
            obj = object_observation(image,depth['depth'],depth['f_px'],o,models)
            if obj is not None:
                indices[box] = len(objects)
                objects.append(obj)
        ref_ids = {k:[indices[b] for b in boxes if b in indices] for k,boxes in refs.items()}
        legacy = {uid:dict(owners=[indices.get(b) for b in boxes],candidates=cs,scores=sc)
                  for uid,(boxes,cs,sc) in local.items()}
        sha = save_new(dest/(key+'.json'),dict(image_sha256=key,size=image.size,objects=objects,
                       detections=ref_ids,legacy=legacy,f_px=depth['f_px'],evidence_verified=False))
        entry = dict(key=key,pixel=pixel,depth=digest(buffer.getvalue()),objects=sha)
        for alias in keys:
            receipts[alias] = entry
        if i%100==0:
            print(i,'/',len(groups),flush=True)
    save_new(run/'geometry_seal.json',receipts)
