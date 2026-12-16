"""Render sealed S1 geometry and measure cyclic blind predictions on original or symbol-only pixels.

The S1 CLI calls layouts(run, report) on CPU and forward(run, report, model)
on one assigned GPU. Writes per-question canvases, prompts and aligned probabilities.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import copy
import math
import hashlib
import io
import json
from pathlib import Path
import re
import os
import socket
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from mirrorframe.spatial_grammar_v3 import parse_spatial_query
from mirrorframe.up_sympl_layout import render_layout
from v3_s1_extract_and_baseline import ASSETS, checked, digest, inputs, save_new


def population(report):
    proto = json.loads((report/'protocol.json').read_bytes())
    manifest = json.loads(checked(report/'protocol_eval_v3.json',proto['ordered_manifest_sha256']))
    by_id = {r['id']:r for r in inputs(report.parent/'v3_s0_readiness')}
    return [by_id[uid] for uid in manifest['ids']]


def rgb(asset):
    with Image.open(io.BytesIO(checked(ASSETS/asset['image'],asset['image_sha256']))) as im:
        return im.convert('RGB')


def sheet(originals,det,up,row,uncertainty):
    panel,gap,pad = 512,18,24
    width = 2*pad+3*panel+2*gap
    sheet = Image.new('RGB',(width,670),'#F5F5F2')
    draw = ImageDraw.Draw(sheet)
    bold = ImageFont.truetype('DejaVuSans-Bold.ttf',22)
    small = ImageFont.truetype('DejaVuSans.ttf',17)
    draw.text((pad,14),row['benchmark']+'  /  '+row['subset'],font=bold,fill='#21252C')
    lines = ['']
    for word in row['question'].split():
        candidate = (lines[-1]+' '+word).strip()
        if draw.textlength(candidate,font=small)>width-2*pad:
            lines.append(word)
        else:
            lines[-1] = candidate
    draw.multiline_text((pad,47),'\n'.join(lines),font=small,fill='#333C49',spacing=3)
    for col,(title,views) in enumerate([('Public observation',originals),('SymPL-Det',[det]),('UP-SymPL',[up])]):
        x = pad+col*(panel+gap)
        draw.rectangle((x,96,x+panel-1,96+panel-1),fill='#DFE1DF')
        for i,im in enumerate(views):
            w = panel//len(views)
            tile = ImageOps.contain(im,(w,panel))
            sheet.paste(tile,(x+i*w+(w-tile.width)//2,96+(panel-tile.height)//2))
        draw.text((x,618),title,font=bold,fill='#263140')
    draw.text((pad+2*(panel+gap)+126,623),
              f"m = {uncertainty['m_proj']:.2f}   "+', '.join(uncertainty['flags']),font=small,fill='#4B5560')
    return sheet


def sample_slot(row):
    bench,sub = row['benchmark'],row['subset']
    if bench=='3DSRBench' and sub in ('orientation_on_the_left','orientation_in_front_of','multi_object_facing'):
        return sub
    if bench=='COMFORT' and sub in ('intrinsic','addressee'):
        return 'comfort_'+sub
    if bench=='CV-Bench' and sub in ('Relation','Distance'):
        return 'cv_'+sub
    if bench=='MirrorQA' and sub=='dev':
        return 'mirror_dev'
    if bench.startswith('P5'):
        return 'p5_'+sub
    if bench=='BLINK' and sub in ('Multi-view_Reasoning','Spatial_Relation'):
        return 'blink_'+sub
    return None


def save_image(path,image):
    stream = io.BytesIO()
    image.save(stream,format='PNG')
    data = stream.getvalue()
    sha = digest(data)
    if path.exists():
        checked(path,sha)
    else:
        with path.open('xb') as fh:
            fh.write(data)
    return sha


def dev_views(row, cache, folder, run):
    """Generate box-derived virtual views and a raw-OA body ablation before scoring."""
    raw = copy.deepcopy(cache)
    for obj in raw['objects']:
        obj['fusion'] = dict(mu_fuse=obj['oa']['mu_oa'],sigma_theta=obj['oa']['sigma_theta_oa'])
    ablated = render_layout(row,[raw])
    result = dict(raw_index=ablated.geometric_index, raw_margin=ablated.m_proj, views={})
    local = cache['legacy'][row['id']]
    if not local['scores']:
        return result
    candidate = local['candidates'][int(np.argmax(local['scores']))]
    idx = local['owners'][candidate['owner_index']]
    if idx is None:
        return result
    def center(box):
        return [(box[0]+box[2])/2,(box[1]+box[3])/2]
    target = center(candidate['box'])
    owner = center(cache['objects'][idx]['box'])
    w,h = cache['size']
    scale = max(w,h)
    direction = np.array([owner[0]-w/2,h/2-owner[1]])
    resolution = .5/scale
    # This is a virtual orthographic plane with an explicitly given heading.
    # The only inputs are the public image dimensions and observed box centers.
    result['public_boxes'] = dict(target=candidate['box'],owner=cache['objects'][idx]['box'],size=cache['size'])
    for view in ('Dev-Screen','Dev-Allo'):
        if view=='Dev-Allo' and np.linalg.norm(direction)<.5:
            continue
        theta = math.atan2(-direction[0],-direction[1]) if view=='Dev-Allo' else math.pi
        theta_sd = .5/max(.5,np.linalg.norm(direction)) if view=='Dev-Allo' else 0.
        ref = dict(p=[0,0,1],sigma_p=[resolution,0,resolution],score=1.,
                   oa=dict(azimuth_deg=math.degrees(theta)),fusion=dict(mu_fuse=theta,sigma_theta=theta_sd))
        point = dict(p=[(target[0]-w/2)/scale,0,1+(h/2-target[1])/scale],
                     sigma_p=[resolution,0,resolution],score=1.)
        spec = dict(id=row['id'],options=['left','right'])
        if view=='Dev-Screen':
            spec.update(benchmark='CV-Bench',subset='Relation',
                        question='Where is the candidate located with respect to the observer?')
        else:
            spec.update(benchmark='3DSRBench',subset='orientation_on_the_left',
                        question="If I stand at the observer's position facing where it is facing, is the candidate on the left or right of me?")
        frame = dict(objects=[ref,point],detections={'candidate':[1],'observer':[0]},legacy={})
        layout = render_layout(spec,[frame])
        path = folder/(row['id']+'_'+view+'.png')
        result['views'][view] = dict(question=layout.question,options=layout.options,flags=layout.flags,
             m_proj=layout.m_proj,geometric_index=layout.geometric_index,sha256=save_image(path,layout.image),
             path=str(path.relative_to(run)))
    return result


def layouts(run,report):
    rows = population(report)
    seals = json.loads((run/'geometry_seal.json').read_bytes())
    extra = json.loads((run/'supplement_seal.json').read_bytes()) if (run/'supplement_seal.json').exists() else {}
    folder = run/'layouts'
    folder.mkdir(exist_ok=True)
    sample_dir = run/'samples'
    sample_dir.mkdir(exist_ok=True)
    manifest = {}
    def render_one(row):
        frames = []
        for asset in [row,*row['extra_images']]:
            key = asset['image_sha256']
            base = seals[key].get('key',key)
            cache = json.loads(checked(run/'geometry'/base[:2]/(base+'.json'),seals[key]['objects']))
            if key in extra:
                patch = json.loads(checked(run/'supplement'/(key+'.json'),extra[key]))
                for index,posture in patch.get('posture',{}).items():
                    cache['objects'][int(index)].update(posture)
                cache['objects'].extend(patch['objects'])
                cache['detections'].update(patch['detections'])
            frames.append(cache)
        uid = row['id']
        folder2 = folder/uid[:2]
        folder2.mkdir(exist_ok=True)
        meta = {}
        for mode in ('SymPL-Det','UP-SymPL'):
            view = render_layout(row,frames,mode)
            name = uid+'_'+mode+'.png'
            meta[mode] = dict(path=str((folder2/name).relative_to(run)), sha256=save_image(folder2/name,view.image),
                              question=view.question, options=view.options, m_proj=view.m_proj,
                              flags=view.flags)
            if (row['benchmark'],row['subset'])==('MirrorQA','dev'):
                meta[mode]['geometric_index'] = view.geometric_index
        if row['benchmark']=='MirrorQA' and row['subset']=='dev':
            meta['dev'] = dev_views(row,frames[0],folder2,run)
        return uid,meta

    # Disjoint destination paths per ID; chunking bounds memory and keeps the
    # manifest in its frozen order irrespective of worker completion order.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(rows),64):
            manifest.update(pool.map(render_one,rows[start:start+64]))
            if start%640==0:
                print('layouts',start,'/',len(rows),flush=True)
    slots = {}
    for row in rows:
        slot = sample_slot(row)
        if slot:
            view = manifest[row['id']]['UP-SymPL']
            if 'missing_entity' not in view['flags']:
                slots.setdefault(slot,[]).append(row)
    samples = {}
    for slot,items in sorted(slots.items()):
        def rank(row):
            meta = manifest[row['id']]['UP-SymPL']
            return ('multi_instance_ambiguous' in meta['flags'],meta['m_proj']<.15,row['id'])
        candidates = sorted(items,key=rank)
        for i,row in enumerate(candidates):
            meta = manifest[row['id']]
            images = []
            for mode in ('SymPL-Det','UP-SymPL'):
                item = meta[mode]
                with Image.open(io.BytesIO(checked(run/item['path'],item['sha256']))) as im:
                    images.append(im.convert('RGB'))
            if slot in ('multi_object_facing','blink_Multi-view_Reasoning') and i<len(candidates)-1:
                colors = np.asarray(images[1])
                centers = []
                for color in ((229,47,56),(39,116,239)):
                    coords = np.argwhere(np.all(colors==color,axis=2))
                    if len(coords):
                        centers.append(np.median(coords,axis=0))
                if len(centers)<2 or np.linalg.norm(centers[0]-centers[1])<18:
                    continue
            assets = [row,*row['extra_images']]
            im = sheet([rgb(a) for a in assets],*images,row,meta['UP-SymPL'])
            spec = parse_spatial_query(row)
            samples[slot] = dict(id=row['id'],frame=spec.frame,relation=spec.relation,
                images=[a['image_sha256'] for a in assets],m_proj=meta['UP-SymPL']['m_proj'],
                flags=meta['UP-SymPL']['flags'],sha256=save_image(sample_dir/(slot+'.png'),im))
            break
    save_new(run/'samples.json',samples)
    save_new(run/'layouts.json',manifest)
    return samples


def score_rotations(model,processor,images,question,options):
    import torch
    n = len(options)
    raw_options = [re.sub(r'^\s*[A-Z][.)]\s*','',o) for o in options]
    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:n]
    orders = [[(j+k)%n for j in range(n)] for k in range(n)]
    chats = []
    for order in orders:
        text = '\n'.join([question,*[f'{alphabet[j]}. {raw_options[k]}' for j,k in enumerate(order)],
                          'Answer with the option letter only.'])
        chats.append([dict(role='user',content=[*[dict(type='image',image=im) for im in images],
                                                dict(type='text',text=text)])])
    token_ids = [processor.tokenizer.encode(c,add_special_tokens=False) for c in alphabet]
    if any(len(t)!=1 for t in token_ids) or len(set(t[0] for t in token_ids))!=n:
        raise ValueError('option tokens')
    @torch.inference_mode()
    def measure(messages):
        try:
            template_args = {'enable_thinking':False} if 'enable_thinking' in str(processor.chat_template) else {}
            batch = processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                    return_dict=True,return_tensors='pt',processor_kwargs={'padding':True},
                    **template_args).to(model.device)
            z = model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1,[t[0] for t in token_ids]].float()
            return z.softmax(-1).cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            if len(messages)==1:
                raise
        # Release the failed batch and its exception traceback before retrying.
        batch = None
        torch.cuda.empty_cache()
        mid = len(messages)//2
        return np.concatenate((measure(messages[:mid]),measure(messages[mid:])))
    p = measure(chats)
    if not np.isfinite(p).all():
        raise ValueError('nonfinite probabilities')
    aligned = np.take_along_axis(p,np.argsort(orders,axis=1),axis=1)
    return dict(probabilities=aligned.tolist(),prediction=int(np.argmax(aligned.sum(axis=0,dtype=np.float64))),
                rotations=np.argmax(aligned,axis=1).tolist())


def forward(run,report,model_name):
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor
    torch.set_num_threads(4)
    proto = json.loads((report/'protocol.json').read_bytes())
    if model_name not in proto['models'] or torch.cuda.device_count()!=1:
        raise ValueError('invalid model or GPU allocation')
    layouts_db = json.loads((run/'layouts.json').read_bytes())
    rows = population(report)
    folder = run/'blind'
    folder.mkdir(exist_ok=True)
    receipt_path = folder/(model_name+'.receipt.json')
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_bytes())
        checked(run/receipt['path'],receipt['sha256'])
        return
    if torch.cuda.mem_get_info()[0] < 18*2**30:
        raise RuntimeError('assigned GPU has less than 18 GiB available')
    path = Path('/root/nas/model')/model_name
    if model_name.startswith('Qwen2.5'):
        s0 = report.parent/'v3_s0_readiness'
        attestation = json.loads(checked(s0/'seal.json','f3523f79fe9923fa4a4eb22bb77c32d0397fab2ec0dbd0341e775a133ef33435'))
        readiness = json.loads(checked(s0/'readiness.json',attestation['reports']['readiness.json']))
        snapshot = readiness['snapshots']['Qwen/'+model_name]
        checked(path/'symguard_snapshot.json',snapshot['sha256'])
        model_identity = dict(revision=snapshot['revision'],manifest=snapshot['sha256'])
    else:
        r0 = report.parent/'v2_r0_readiness'
        attestation = json.loads(checked(r0/'seal.json','65d88345b502ed724d2774f4d80fc1efb71cdc0c313a5bb3b773ba59c17c188a'))
        readiness = json.loads(checked(r0/'R0_readiness.json',attestation['R0_readiness.json']))
        shards = {k:v for k,v in readiness['assets']['qwen_shards_by_manifest_and_size'].items() if Path(k).parent==path}
        if not shards or any(Path(k).stat().st_size!=v['bytes'] for k,v in shards.items()):
            raise ValueError('unexpected Qwen3.5 weight inventory')
        model_identity = dict(shards=shards,source=attestation['R0_readiness.json'])
    processor = AutoProcessor.from_pretrained(path,local_files_only=True)
    processor.tokenizer.padding_side = 'left'
    processor.image_processor.max_pixels = 262144
    processor.image_processor.size['longest_edge'] = 262144
    model = AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                device_map={'':0},attn_implementation='sdpa').eval()
    attempt = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+socket.gethostname()
    dest = folder/'attempts'/(model_name+'_'+attempt+'.jsonl')
    dest.parent.mkdir(exist_ok=True)
    h = hashlib.sha256()
    count = Counter()
    with dest.open('xb') as out:
        for row in rows:
            if row['benchmark']=='MirrorQA' and row['subset']=='train':
                continue
            uid = row['id']
            direct = score_rotations(model,processor,[rgb(a) for a in [row,*row['extra_images']]],
                                     row['question'],row['options'])
            record = {'id':uid,'Direct-Cyclic':direct}
            methods = ['SymPL-Det']
            if row['benchmark']=='MirrorQA' and row['subset']=='dev':
                methods.append('UP-SymPL-Geo')
            for method in methods:
                meta = layouts_db[uid]['SymPL-Det' if method=='SymPL-Det' else 'UP-SymPL']
                with Image.open(io.BytesIO(checked(run/meta['path'],meta['sha256']))) as im:
                    record[method] = score_rotations(model,processor,[im.convert('RGB')],meta['question'],meta['options'])
                if method=='UP-SymPL-Geo':
                    record[method].update(geometric_index=meta['geometric_index'],m_proj=meta['m_proj'],flags=meta['flags'])
            if 'dev' in layouts_db[uid]:
                record['derived'] = {}
                for name,item in layouts_db[uid]['dev']['views'].items():
                    with Image.open(io.BytesIO(checked(run/item['path'],item['sha256']))) as im:
                        record['derived'][name] = score_rotations(model,processor,[im.convert('RGB')],item['question'],item['options'])
            data = (json.dumps(record,allow_nan=False)+'\n').encode()
            out.write(data)
            h.update(data)
            count.update(record.keys()-{'id'})
            if count['Direct-Cyclic']%100==0:
                out.flush()
                print(model_name,count,flush=True)
    save_new(receipt_path,dict(path=str(dest.relative_to(run)),sha256=h.hexdigest(),counts=count,
             host=socket.gethostname(),pid=os.getpid(),gpu=torch.cuda.get_device_name(),job=os.environ.get('GPUQ_JOB_ID'),
             model=model_identity,attempt=attempt,protocol=proto['ordered_manifest_sha256'],max_pixels=262144,
             dtype='bfloat16',attention='sdpa',cyclic_pool='mean aligned probabilities'))
