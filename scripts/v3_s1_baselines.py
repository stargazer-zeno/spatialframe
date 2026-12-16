"""Render sealed S1 geometry and measure cyclic blind predictions on original or symbol-only pixels.

The S1 CLI calls layouts(run, report) on CPU and forward(run, report, model)
on one assigned GPU. Writes per-question canvases, prompts and aligned probabilities.
"""
from collections import Counter
import copy
import math
import hashlib
import io
import json
from pathlib import Path
import re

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


def sheet(originals,det,up,row):
    sheet = Image.new('RGB',(1200,470),'#F5F5F2')
    draw = ImageDraw.Draw(sheet)
    bold = ImageFont.truetype('DejaVuSans-Bold.ttf',18)
    small = ImageFont.truetype('DejaVuSans.ttf',15)
    draw.text((12,13),row['benchmark']+'  /  '+row['subset'],font=bold,fill='#21252C')
    for col,(title,views) in enumerate([('Public observation',originals),('SymPL-Det',[det.image]),('UP-SymPL',[up.image])]):
        x = col*400+10
        for i,im in enumerate(views):
            w = 380//len(views)
            tile = ImageOps.contain(im,(w,365))
            sheet.paste(tile,(x+i*w+(w-tile.width)//2,45+(365-tile.height)//2))
        draw.text((x,428),title,font=small,fill='#263140')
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
    with path.open('xb') as fh:
        fh.write(data)
    return digest(data)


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
    folder.mkdir()
    sample_dir = run/'samples'
    sample_dir.mkdir()
    manifest = {}
    samples = {}
    for row in rows:
        frames = []
        for asset in [row,*row['extra_images']]:
            key = asset['image_sha256']
            cache = json.loads(checked(run/'geometry'/key[:2]/(key+'.json'),seals[key]['objects']))
            if key in extra:
                patch = json.loads(checked(run/'supplement'/(key+'.json'),extra[key]))
                cache['objects'].extend(patch['objects'])
                cache['detections'].update(patch['detections'])
            frames.append(cache)
        uid = row['id']
        folder2 = folder/uid[:2]
        folder2.mkdir(exist_ok=True)
        rendered = {}
        meta = {}
        for mode in ('SymPL-Det','UP-SymPL'):
            view = render_layout(row,frames,mode)
            rendered[mode] = view
            name = uid+'_'+mode+'.png'
            meta[mode] = dict(path=str((folder2/name).relative_to(run)), sha256=save_image(folder2/name,view.image),
                              question=view.question, options=view.options, m_proj=view.m_proj,
                              flags=view.flags, geometric_index=view.geometric_index)
        if row['benchmark']=='MirrorQA' and row['subset']=='dev':
            meta['dev'] = dev_views(row,frames[0],folder2,run)
        manifest[uid] = meta
        slot = sample_slot(row)
        if slot and slot not in samples and not {'missing_entity','unsupported_predicate'}.intersection(rendered['UP-SymPL'].flags):
            im = sheet([rgb(a) for a in [row,*row['extra_images']]],rendered['SymPL-Det'],rendered['UP-SymPL'],row)
            samples[slot] = dict(id=uid,sha256=save_image(sample_dir/(slot+'.png'),im))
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
    with torch.inference_mode():
        batch = processor.apply_chat_template(chats,tokenize=True,enable_thinking=False,add_generation_prompt=True,
                                              return_dict=True,return_tensors='pt',padding=True).to(model.device)
        z = model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1,[t[0] for t in token_ids]].float()
        p = z.softmax(-1).cpu().numpy()
    if not np.isfinite(p).all():
        raise ValueError('nonfinite probabilities')
    aligned = np.take_along_axis(p,np.argsort(orders,axis=1),axis=1)
    return dict(probabilities=aligned.tolist(),prediction=int(np.argmax(aligned.sum(axis=0,dtype=np.float64))),
                rotations=np.argmax(aligned,axis=1).tolist())


def forward(run,report,model_name):
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor
    proto = json.loads((report/'protocol.json').read_bytes())
    if model_name not in proto['models'] or torch.cuda.device_count()!=1:
        raise ValueError('invalid model or GPU allocation')
    layouts_db = json.loads((run/'layouts.json').read_bytes())
    rows = population(report)
    folder = run/'blind'
    folder.mkdir(exist_ok=True)
    path = Path('/root/nas/model')/model_name
    processor = AutoProcessor.from_pretrained(path,local_files_only=True)
    processor.tokenizer.padding_side = 'left'
    processor.image_processor.max_pixels = 262144
    processor.image_processor.size['longest_edge'] = 262144
    model = AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                device_map={'':0},attn_implementation='sdpa').eval()
    dest = folder/(model_name+'.jsonl')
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
    save_new(folder/(model_name+'.receipt.json'),dict(sha256=h.hexdigest(),counts=count))
