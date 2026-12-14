"""Prepare the public P5 candidate universe, collect physical forwards and seal R5.

Run prepare|forward|seal RUN in order. Only public drafts, pixels, blind receipts
and frozen training assets enter these stages. Benchmark membership stays closed.
"""
import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from mirrorframe.frame_geometry_v2 import IMAGE, parse_reference_frame
from v2_r1_evaluate import SEEDS, load, write
from v2_r3_build_data import ROOT, R2, checked, digest, evidence, local_view, normal_box, semantic

OLD = ROOT.parent / 'ag-agent-paper-v1/artifacts/runs'
COL = OLD / 'p5_collection_20261209T005550Z_pengxingchen-91'
PRE = OLD / 'p5_final_preflight_20261209T150306Z_pengxingchen-91'
PRE_SHA = '3968f0faa06153a7f48800782debab38e3041fa84dc2b865835b5b3b77b60feb'
FINAL = OLD / 'p5_final_20261209T153215Z_pengxingchen-91'
R1 = ROOT / 'artifacts/runs/v2_r1_20261213T123927Z_pengxingchen-91'
R3 = ROOT / 'artifacts/runs/v2_r3_20261213T175950Z_pengxingchen-91'
R4 = ROOT / 'artifacts/runs/v2_r4_20261214T063546Z_pengxingchen-91'
REPORT = ROOT / 'reports/v2_r5_blind_consensus'
ANCHORS = dict(v2_r0_readiness='65d88345b502ed724d2774f4d80fc1efb71cdc0c313a5bb3b773ba59c17c188a',
    v2_r1_dual_frame='539dc02c41e0a9b3d941bcbde7ce4b890a8604ea1e848fec87816a043811bf0f',
    v2_r2_local_stack='bb7ab5cc5a1c6c1553519a734ff66955b1065dc4ac61ec976e3c3f982a935072',
    v2_r3_evidence_sft='2af3bcb542c1313757b7297bb78aa916a90f69902b0b3ef821b19408ce3416e1',
    v2_r4_frameguard_rl='244cdd42b5c55b206c78aa7254b7d5b91b19128c4a0012721e96e29709bab352')
POINTS = ('CE-High','CE-Balanced','CE-Budget-Aligned','RL-High','RL-Balanced')
SIZES = ('4B','9B')
PUBLIC_SHA = '188e8398bee1c9b8d43d2d6ce1cbe424459aa865b5ff103c3e65a2985e2ca303'
PUB = {'id','image','image_sha256','question','options'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def upstream(stage):
    return load(ROOT/'reports'/stage/'seal.json', ANCHORS[stage])


def public_rows(drafts, history, covered, folder):
    rows = []
    for d in drafts:
        require(set(d)=={'key','sha256','family','group','image','draft'}, 'draft schema')
        prompt = d['draft']
        require(set(prompt)=={'body_question','screen_question','target','owner','options'}, 'prompt schema')
        require(d['sha256'] not in history, 'historical pixel overlap')
        for frame in ('body','screen'):
            uid = hashlib.sha256((d['key']+'|'+frame).encode()).hexdigest()[:24]
            opts = prompt['options'] if frame=='body' else ['Left','Right']
            question = prompt[frame+'_question']
            require(isinstance(question,str) and all(isinstance(o,str) for o in opts), 'public text')
            row = dict(id=uid,image=str(folder/d['image']),image_sha256=d['sha256'],question=question,
                       options=[f'{letter}. {o}' for letter,o in zip('ABCD',opts)])
            if uid in covered:
                require(set(covered[uid])==PUB and covered[uid]==row,'P5 public release differs')
            part = re.search(r'\b(hand|foot|arm|leg|knee|wrist|shoulder|elbow|ankle|eye|ear)\b',question,re.I)
            rows.append(dict(**row,source_group=d['group'],category='human' if d['family']=='human2' else 'animal',
                             part=part[0].lower() if part else None,covered=uid in covered,frame=frame))
    require(len({r['id'] for r in rows})==len(rows) and set(covered)<={r['id'] for r in rows},'public ID axis')
    return rows


def historical_files():
    audit = load(ROOT/'reports/paper_p5_final/audit.json')
    blind = load(FINAL/'blind/seal.json',audit['prediction_seal'])
    source = {'evidence.json':audit['evidence'], **blind['files']}
    for size in SIZES:
        for seed in ('base',*SEEDS):
            for kind in (('raw',) if seed=='base' else ('raw','views')):
                name = f'{kind}/{size}/{seed}/scores.jsonl'
                seal = load((FINAL/name).parent/'seal.json')
                source[name] = seal['rows']
                if kind=='views':
                    source['items.json'] = seal['inputs']
                else:
                    require(seal['release']==blind['release'],'raw release mismatch')
    for name,sha in source.items():
        checked(FINAL/name,sha)
    return source


def prepare(run):
    for stage in ANCHORS:
        upstream(stage)
    anchors = load(ROOT/'reports/paper_p5_collection/audit.json')['receipts']
    history = load(COL/'history.json',anchors['history.json'])['fingerprints']
    drafts = load(COL/'frozen_drafts.json',load(COL/'draft_seal.json',anchors['draft_seal.json'])['sha256'])
    audit = load(PRE/'audit.json',PRE_SHA)
    released = []
    for name,sha in audit['inputs'].items():
        require(name in ('body_inputs.jsonl','screen_inputs.jsonl'),'unexpected public file')
        released.extend(map(json.loads,checked(PRE/name,sha).read_bytes().splitlines()))
    rows = public_rows(drafts,history,{r['id']:r for r in released},COL)
    images = {Path(r['image']):r['image_sha256'] for r in rows}
    missing = [r for r in rows if not r['covered']]
    require((len(history),len(images),len(set(images.values())),len(rows),len(released),len(missing),
             len({r['image'] for r in missing}))==(5853,400,400,800,624,176,88),'candidate universe')
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda kv: checked(*kv),images.items()))
    # Only R1's missing-member IDs are needed to reconstruct the evaluation union.
    coverage = load(ROOT/'reports/v2_r1_dual_frame/metrics.json',
        'a2a5b510b5b7505dfab768f0fc21023fcc9a411d0d7e6c481b2b4e3c93053a2d')['coverage']
    extra = {}
    for field,n in [('body',31),('screen',55)]:
        ids = {r['id'] for r in coverage['consensus_covered/'+field]['missing_members']}
        require(len(ids)==n and ids<={r['id'] for r in missing if r['frame']==field},'R1 missing member axis')
        extra[field] = ids
    for row in rows:
        row['evaluation_union'] = row['covered'] or row['id'] in extra[row['frame']]
    evaluation = [r for r in rows if r['evaluation_union']]
    require(len(evaluation)==710 and len({r['image_sha256'] for r in evaluation})==378,'evaluation union')
    hashes = historical_files()
    run.mkdir(parents=True,exist_ok=False)
    write(run/'public_manifest.json',dict(rows=rows,upstream=ANCHORS,historical=hashes,
          inventory=dict(candidate_images=400,candidate_questions=800,historical_images=5853,
          overlapping_images=0,covered_images=312,covered_questions=624,new_raw_images=88,new_raw_questions=176,
          evaluation_images=378,evaluation_questions=710,incremental_evaluation_images=66,
          incremental_evaluation_questions=86,local_observations=710,local_marked_question_axes=710,r3_local_questions=710,r3_hybrid_questions=624)))


def index(rows):
    result = {r['id']:r for r in rows}
    require(len(result)==len(rows),'duplicate question')
    return result


# R5 public candidate projection. R1 has no exported SCREEN_DEADZONE.
SCREEN_DEADZONE = 0.02


def screen_side(box, dims):
    cx = 0.5 * (box[0] + box[2]) / dims[0]
    if cx <= 0.5 - SCREEN_DEADZONE:
        return 'left'
    if cx >= 0.5 + SCREEN_DEADZONE:
        return 'right'
    return ''


def frame_aligned_observation(row, obs, dims):
    if parse_reference_frame(row['question'], row['options']) != IMAGE:
        return obs
    return dict(obs, candidates=[dict(c, anatomy=screen_side(c['box'], dims))
                                 for c in obs['candidates']])


def observe(rows, stack):
    from mirrorframe.animal_pose_local import annotate_candidates
    from mirrorframe.local_selector_v2 import view
    from v2_r2_collect import geometry, nms, target_part
    locator,animal,selector = stack
    result = {}
    for row in rows:
        with Image.open(checked(Path(row['image']),row['image_sha256'])) as src:
            image = src.convert('RGB')
        part = target_part(row)
        rec = geometry(locator,animal,image,row['category'],part)
        annotate_candidates(rec['candidates'],part,rec['owners'])
        candidates = nms(rec['candidates'],*image.size,limit=8)
        for c in candidates:
            c['screen_side'] = screen_side(c['box'], image.size)
        crops = [view(image,rec['owners'][c['owner_index']]['box'],c['box']) for c in candidates]
        scores = selector.score(image,row['question'],crops)
        require(len(scores)==len(candidates) and np.isfinite(scores).all(),'selector axis')
        result[row['id']] = dict(id=row['id'],image_sha256=row['image_sha256'],public_question=row['question'],
            dims=image.size,candidates=candidates,owners=rec['owners'],scores=scores,api_calls=0,format_errors=0,evidence_verified=False)
    return result


def history_bank(manifest,name):
    path = checked(FINAL/name,manifest['historical'][name])
    return index(list(map(json.loads,path.read_bytes().splitlines())) if name.endswith('.jsonl') else load(path))


def model_scores(run, manifest, size, reader, observations, cuts):
    import torch
    from mirrorframe.local_selector_v2 import choose, view
    from native_answer_rl import forward as original
    from paper_p2_forward import measure
    from score_native_gain_gate import rotations
    from v2_r2_forward import load_adapter, option
    from v2_r3_train import encode, messages, restore_fp32
    from mirrorframe.frame_geometry_v2 import parse_reference_frame

    rows = manifest['rows']
    proc = reader.proc
    require([proc.tokenizer.encode(x,add_special_tokens=False) for x in 'ABCD']==[[32],[33],[34],[35]],'token axis')
    model = None
    poses = history_bank(manifest,'evidence.json')
    items = history_bank(manifest,'items.json')
    name = 'geometry/p5.json'
    geos = index(load(R1/name,upstream('v2_r1_dual_frame')['files'][name]))
    for seed in ('base',*SEEDS):
        if seed!='base':
            model,_ = load_adapter(reader,size,seed,model)
        active = model if model is not None else reader.model
        raw = history_bank(manifest,f'raw/{size}/{seed}/scores.jsonl')
        records = {}
        for row in rows:
            key = row['id']
            require((key in raw)==row['covered'],'historical raw axis')
            scores = raw[key]['scores'] if key in raw else [
                original(active,proc,dict(row,options=opts)).tolist() for _,_,opts in rotations(row['options'])]
            record = dict(id=key,raw=scores,options=row['options'],image_sha256=row['image_sha256'])
            records[key] = record
            if seed=='base' or not row['evaluation_union']:
                continue
            rec = observations[key]
            k = choose(rec['scores'],cuts[size]['accept'],cuts[size]['gap'])
            record.update(marked=scores,vote=None,selected=k)
            if k is not None:
                c = rec['candidates'][k]
                with Image.open(row['image']) as src:
                    crop = view(src.convert('RGB'),rec['owners'][c['owner_index']]['box'],c['box'])
                record.update(marked=measure(active,proc,[crop],row,None)['logits'],vote=option(row,c))
        if size=='4B' and seed!='base':
            folder = R3/seed/seed
            audit = load(R3/'training_audit.json',upstream('v2_r3_evidence_sft')['training_audit.json'])[seed]
            checked(folder/'adapter_model.safetensors',audit['weights'])
            checked(folder/'adapter_config.json',audit['config'])
            model.load_adapter(folder,adapter_name='dual'+seed,is_trainable=False)
            restore_fp32(model,'dual'+seed,folder)
            model.set_adapter('dual'+seed)
            model.eval()
            for row in rows:
                if not row['evaluation_union']:
                    continue
                key = row['id']
                r = dict(row,options=list(map(semantic,row['options'])),frame=parse_reference_frame(row['question'],row['options']))
                with Image.open(row['image']) as im:
                    dims = im.size
                local,_ = local_view(r,frame_aligned_observation(row, observations[key], dims),cuts[size],dims)
                views = {'local':local}
                if row['covered']:
                    it,g = items[key],geos[key]
                    obs = load(Path(it['tool_record']),it['tool_record_sha256'])['observation']
                    fields = (obs.get('tool') or {}).get('observations') or {}
                    box = normal_box(poses[key].get('target_box'),(1000,1000)) or normal_box(fields.get('target_box'),dims)
                    norm = Path(it['tool_record']).parents[1]/'items'/key/'normalized_geometry.json'
                    if not box and norm.exists():
                        value = load(norm).get('value') or {}
                        if value.get('status')=='ok':
                            box = normal_box(value.get('target_box'),(1000,1000))
                    views['hybrid'] = evidence('hybrid',r['options'][g['index']] if g['index'] is not None else None,
                                               box,g['margin'],g['flags'])
                records[key]['dual'] = {}
                for track,v in views.items():
                    n = len(r['options'])
                    batch = encode(proc,messages(r,v,range(n)),model.device)
                    z = model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1,32:32+n].float()
                    records[key]['dual'][track] = z.tolist()
        write(run/f'forward/{size}/{seed}.json',list(records.values()))


def forward(run):
    import gc
    import torch
    from mirrorframe.local_selector_v2 import Selector
    from v2_r2_collect import load_stack, MODELS
    require(torch.cuda.device_count()==1,'one allocated GPU required')
    manifest = load(run/'public_manifest.json',PUBLIC_SHA)
    stack = load_stack()
    obs = observe([r for r in manifest['rows'] if r['evaluation_union']],stack)
    reader = stack[2]
    del stack
    write(run/'forward/observations.json',list(obs.values()))
    cal = load(R2/'calibration.json',upstream('v2_r2_local_stack')['calibration.json'])
    cuts = {size:cal['sizes'][size]['final'] for size in SIZES}
    with torch.inference_mode():
        for size in ('9B','4B'):
            if size=='4B':
                reader = Selector(MODELS/'Qwen3.5-4B')
            model_scores(run,manifest,size,reader,obs,cuts)
            del reader
            gc.collect()
            torch.cuda.empty_cache()
    paths = ['public_manifest.json','forward/observations.json',*[
        f'forward/{s}/{k}.json' for s in SIZES for k in ('base',*SEEDS)]]
    write(run/'forward/manifest.json',{p:digest(run/p) for p in paths})


def methods(size,covered):
    names = ['Base','SFT-Single','SFT-Cyclic','FrameGuard-Local-R2']
    if size=='4B':
        names += ['Local '+m for m in ('R3-Pooled-Cyclic',*POINTS)]
    if covered:
        names += ['Gemini-3.8-Flash Direct','Hybrid R-Marked','Hybrid Init','Hybrid FrameGuard-R1']
        if size=='4B':
            names += ['Hybrid '+m for m in ('R3-Pooled-Cyclic',*POINTS)]
    return names


def replay(records,models,picks):
    import torch
    from v2_r4_train_and_eval import tensors, infer
    data = tensors(records)
    result = [dict() for _ in records]
    with torch.no_grad():
        for name in POINTS:
            point = picks[name]
            prob,post = infer(models[name.split('-')[0],point['cost']],data)
            for i,r in enumerate(records):
                call = bool(prob[i]>=point['cut'])
                idx = int(post[i]) if call else r['raw']
                require(not (r['guard'] and r['geo']==r['raw']) or idx==r['geo'],'consensus guard broken')
                result[i][name] = ([r['order'][idx]]*r['n'],call)
    return result


def frozen_policy(track,seed,records):
    import torch
    from v2_r4_train_and_eval import Policy
    hashes = upstream('v2_r4_frameguard_rl')['fits']
    name = f'oof_{track}_{seed}.json'
    picks = load(R4/name,hashes[name])['picks']
    models = {}
    for point in POINTS:
        method,cost = point.split('-')[0],picks[point]['cost']
        if (method,cost) in models:
            continue
        net = Policy(len(records[0]['pre']),records[0]['post'].shape[1])
        name = f'{track}_{seed}_{method}_{cost}.pt'
        net.load_state_dict(torch.load(checked(R4/name,hashes[name]),map_location='cpu',weights_only=True))
        models[method,cost] = net.eval()
    return replay(records,models,picks)


def physical(logits,n):
    z = np.asarray(logits,dtype=float)
    require(z.shape==(n,n) and np.isfinite(z).all(),'physical logit axis')
    return [(i+int(np.argmax(v)))%n for i,v in enumerate(z)]


def endpoints(rows,obs,base,bank,manifest,size,seed):
    from mirrorframe.frame_geometry_v2 import parse_reference_frame
    from v2_r2_forward import cyclic
    from v2_r4_train_and_eval import features
    name = f'blind/p5/{size}/{seed}.json'
    r1seal = upstream('v2_r1_dual_frame')['files']
    prior = index(load(R1/name,r1seal[name]))
    geom = index(load(R1/'geometry/p5.json',r1seal['geometry/p5.json']))
    legacy = history_bank(manifest,f'blind/{size}/{seed}.json')
    marked = history_bank(manifest,f'views/{size}/{seed}/scores.jsonl')
    ids = {r['id'] for r in rows}
    covered = {r['id'] for r in rows if r['covered']}
    require(set(base)==set(bank)==ids,'incomplete original forward axes')
    for row in rows:
        for scores in (base[row['id']],bank[row['id']]):
            require(scores['options']==row['options'] and scores['image_sha256']==row['image_sha256'],'original axis')
            physical(scores['raw'],len(row['options']))
    rows = [r for r in rows if r['evaluation_union']]
    require(set(obs)=={r['id'] for r in rows} and set(prior)==set(legacy)==set(geom)==set(marked)==covered,
            'incomplete forward axes')
    result,tracks = {},{'local':[],'hybrid':[]}
    for row in rows:
        key,opts = row['id'],row['options']
        n = len(opts)
        b,r,o = base[key],bank[key],obs[key]
        require(all(x['options']==opts and x['image_sha256']==row['image_sha256'] for x in (b,r))
                and o['image_sha256']==row['image_sha256'] and o['public_question']==row['question']
                and o['api_calls']==o['format_errors']==0,'public axes or local receipt')
        direct = cyclic(opts,r['raw'])
        require(len(set(direct))==1,'rotation-dependent pooled direct')
        physical(r['marked'],n)
        vote = r['vote']
        preds = {'Base':physical(b['raw'],n),'SFT-Single':physical(r['raw'],n),'SFT-Cyclic':direct,
                 'FrameGuard-Local-R2':direct if vote is None else [vote]*n}
        calls = {m:m=='FrameGuard-Local-R2' for m in preds}
        p = {'id':key,'predictions':{'SFT-Cyclic':direct}}
        g = {'id':key,'frame':parse_reference_frame(row['question'],opts)}
        hybrid = None
        if row['covered']:
            p,g = prior[key],geom[key]
            old = legacy[key]
            require(all(old['predictions'][m]==preds[m] for m in ('Base','SFT-Single','SFT-Cyclic')),
                    'historical original readout differs')
            for m,k,c in [('Gemini-3.8-Flash Direct','Gemini Direct',True),('Hybrid R-Marked','R-Marked',old['visual_call']),
                          ('Hybrid Init','Init',old['init_call']),('Hybrid FrameGuard-R1','FrameGuard-R1',True)]:
                preds[m],calls[m] = p['predictions'][k],c
            hybrid = marked[key]['scores'].get('marked',r['raw'])
            physical(hybrid,n)
        result[key] = dict(id=key,predictions=preds,calls=calls)
        if size=='9B':
            continue
        dual = dict(id=key,group=row['source_group'],options=list(map(semantic,opts)),applied={},scores={})
        raw = dict(id=key,values=[dict(direct=v,marked=h) for v,h in zip(r['raw'],hybrid or r['raw'],strict=True)])
        for track in (('local','hybrid') if row['covered'] else ('local',)):
            z = r['dual'][track]
            physical(z,n)
            dual['applied'][track+'/clean'] = True
            dual['scores'][track+'/clean'] = z
            obs_input = frame_aligned_observation(row, o, o['dims']) if track=='local' else o
            f = features((row,raw,dual,dict(r,logits=r['marked'],predictions=preds['FrameGuard-Local-R2']),obs_input,g,p,None),
                         track,'clean',int(seed))
            tracks[track].append(f)
            name = track.title()+' R3-Pooled-Cyclic'
            preds[name],calls[name] = [f['order'][f['pure']]]*n,True
    for track,records in tracks.items():
        if records:
            for f,values in zip(records,frozen_policy(track,seed,records),strict=True):
                out = result[f['id']]
                for name,(pred,called) in values.items():
                    arm = track.title()+' '+name
                    out['predictions'][arm],out['calls'][arm] = pred,called
    return list(result.values())


def validate_bank(rows,bank,size):
    rows = [r for r in rows if r['evaluation_union']]
    require(set(bank)=={r['id'] for r in rows},'incomplete blind question axis')
    for r in rows:
        out = bank[r['id']]
        n = len(r['options'])
        require(set(out['predictions'])==set(out['calls'])==set(methods(size,r['covered'])),'incomplete arm axis')
        for m,p in out['predictions'].items():
            require(len(p)==n and all(type(x) is int and (-int(m=='Gemini-3.8-Flash Direct')<=x<n) for x in p)
                    and type(out['calls'][m]) is bool,'invalid readout')
            if m.startswith(('Local ','Hybrid CE','Hybrid RL','Hybrid R3','FrameGuard-Local','SFT-Cyclic')):
                require(len(set(p))==1,'pooled prediction depends on permutation')


def forward_paths():
    return {'public_manifest.json','forward/observations.json',*[
        f'forward/{size}/{seed}.json' for size in SIZES for seed in ('base',*SEEDS)]}


def blind_paths():
    return {f'blind/{size}/{seed}.json' for size in SIZES for seed in SEEDS}


def seal(run):
    files = load(run/'forward/manifest.json')
    require(set(files)==forward_paths() and files['public_manifest.json']==PUBLIC_SHA,'incomplete forward manifest')
    manifest = load(run/'public_manifest.json',files['public_manifest.json'])
    rows = manifest['rows']
    obs = index(load(run/'forward/observations.json',files['forward/observations.json']))
    for size in SIZES:
        name = f'forward/{size}/base.json'
        base = index(load(run/name,files[name]))
        for seed in SEEDS:
            name = f'forward/{size}/{seed}.json'
            bank = index(load(run/name,files[name]))
            out = endpoints(rows,obs,base,bank,manifest,size,seed)
            validate_bank(rows,index(out),size)
            write(run/f'blind/{size}/{seed}.json',out)
    write(run/'blind/seal.json',dict(upstream=ANCHORS,files={p:digest(run/p) for p in sorted(blind_paths())},
          forward=digest(run/'forward/manifest.json'),public=files['public_manifest.json']))


def verified(run):
    receipt = load(run/'blind/seal.json')
    require(receipt['upstream']==ANCHORS and set(receipt['files'])==blind_paths(),'incomplete blind seal')
    files = load(run/'forward/manifest.json',receipt['forward'])
    require(set(files)==forward_paths() and receipt['public']==files['public_manifest.json']==PUBLIC_SHA,'incomplete forwards')
    for p,h in files.items():
        checked(run/p,h)
    manifest = load(run/'public_manifest.json',receipt['public'])
    rows = manifest['rows']
    require(manifest['upstream']==ANCHORS and len(index(rows))==800 and sum(r['covered'] for r in rows)==624,'public coverage')
    banks = {}
    for size in SIZES:
        banks[size] = []
        for seed in SEEDS:
            name = f'blind/{size}/{seed}.json'
            bank = index(load(run/name,receipt['files'][name]))
            validate_bank(rows,bank,size)
            banks[size].append(bank)
    return rows,banks


def dispatch(run):
    """Submit the prepared run once; cancel this submission if still queued at 60 s."""
    import subprocess
    import time
    checked(run/'public_manifest.json',PUBLIC_SHA)
    require(not (run/'forward').exists(), 'Existing forward directory: retain partial run and prepare a fresh RUN')
    resources = json.loads(subprocess.check_output(['gpuq','resources','--json']))
    idle = any(g['idle'] for node in ('91','188','93') for g in resources[node].get('gpus',[]))
    require(idle,'No idle GPU on 91/188/93')
    cmd = ['gpuq','submit','--project',str(ROOT),'--profile','spatialframe','--gpus','1','--','env',
           'TMPDIR=/tmp','PYTHONPATH=src:scripts','HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1',
           'OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','bash','-ec',
           'python scripts/v2_r5_collect_and_forward.py forward "$1" && '
           'python scripts/v2_r5_collect_and_forward.py seal "$1" && '
           'python scripts/v2_r5_evaluate.py "$1" && python scripts/v2_r5_recount.py "$1"',
           'r5',str(run)]
    job = subprocess.check_output(cmd,text=True).strip()
    print(job,flush=True)
    deadline = time.monotonic()+60
    while True:
        jobs = json.loads(subprocess.check_output(['gpuq','jobs','--json']))
        state = next(row['state'] for row in jobs if row['id']==job)
        if state!='queued':
            print(state,flush=True)
            return
        remaining = deadline-time.monotonic()
        if remaining<=0:
            subprocess.run(['gpuq','cancel',job],check=True)
            return
        time.sleep(min(2,remaining))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','forward','seal','dispatch'))
    parser.add_argument('run',type=Path)
    args = parser.parse_args()
    {'prepare':prepare,'forward':forward,'seal':seal,'dispatch':dispatch}[args.command](args.run.resolve())
