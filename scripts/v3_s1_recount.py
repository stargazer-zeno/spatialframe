"""Seal S1 predictions, score the MirrorQA dev partition, and independently recount released evidence.

Usage: v3_s1_recount.py seal|diagnose|recount RUN REPORT. The independent
audit reads public manifests and blind rows. Only diagnose/recount open the
dev-only official label file, after verifying the complete blind seal.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
import io
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from v3_s1_extract_and_baseline import ASSETS,checked,digest,inputs,save_new

METHODS = ('Direct-Cyclic','SymPL-Det','UP-SymPL-Geo')


def file_hash(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):
            sha.update(chunk)
    return sha.hexdigest()


def require(ok,message):
    if not ok:
        raise ValueError(message)


def registered(report):
    proto = json.loads((report/'protocol.json').read_bytes())
    manifest = json.loads(checked(report/'protocol_eval_v3.json',proto['ordered_manifest_sha256']))
    rows = {r['id']:r for r in inputs(report.parent/'v3_s0_readiness')}
    selected = [rows[k] for k in manifest['ids']]
    require(len(set(manifest['ids']))==len(selected),'duplicate evaluation ID')
    return proto,manifest,selected


def pixels(run,report):
    """Independently audit decoded RGB identity on the frozen S1 population."""
    from PIL import Image
    proto,manifest,rows = registered(report)
    dest = run/'pixel_audit.json'
    if dest.exists() and (run/'pixel_index.json').exists():
        receipt = json.loads(dest.read_bytes())
        require(receipt['protocol']==proto['ordered_manifest_sha256'] and receipt['remaining_overlap']==0,
                'pixel audit mismatch')
        return receipt
    paths, train, evaluation = {},set(),defaultdict(set)
    for row in rows:
        for a in [row,*row['extra_images']]:
            key = a['image_sha256']
            paths[key] = ASSETS/a['image']
            if row['benchmark']=='MirrorQA' and row['subset']=='train':
                train.add(key)
            else:
                evaluation[row['benchmark']].add(key)
    def decode(pair):
        key,path = pair
        with Image.open(io.BytesIO(checked(path,key))) as source:
            im = source.convert('RGB')
            h = hashlib.sha256(struct.pack('>II',*im.size))
            h.update(im.tobytes())
        return key,h.hexdigest()
    with ThreadPoolExecutor(max_workers=4) as pool:
        rgb = dict(pool.map(decode,paths.items()))
    train_pixels = {rgb[key] for key in train}
    overlaps = {b:len(train_pixels & {rgb[k] for k in keys}) for b,keys in evaluation.items()}
    require(not any(overlaps.values()),'decoded RGB overlap with MirrorQA train')
    s0 = report.parent/'v3_s0_readiness'
    seal0 = json.loads(checked(s0/'seal.json','f3523f79fe9923fa4a4eb22bb77c32d0397fab2ec0dbd0341e775a133ef33435'))
    exclusions = json.loads(checked(s0/'readiness.json',seal0['reports']['readiness.json']))['mirrorqa_train_overlap']
    forbidden = {uid for entry in exclusions.values() for uid in entry['exclude_ids']}
    require(forbidden.isdisjoint(manifest['ids']) and forbidden.isdisjoint(manifest['p5_aliases']),'S0 exclusion')
    result = dict(protocol=proto['ordered_manifest_sha256'],encoded_images=len(paths),decoded_images=len(set(rgb.values())),
                  train_pixels=len(train_pixels),per_benchmark_overlap=overlaps,remaining_overlap=sum(overlaps.values()),
                  s0_excluded_ids=len(forbidden))
    save_new(run/'pixel_index.json',rgb)
    save_new(dest,result)
    return result


def index_depth(run,report):
    """Identify interchangeable depth payloads; preserve term-specific object records."""
    import numpy as np
    pixels(run,report)
    rgb = json.loads((run/'pixel_index.json').read_bytes())
    geometry = json.loads((run/'geometry_seal.json').read_bytes())
    require(set(rgb)==set(geometry),'depth/image axis')
    groups = defaultdict(list)
    for key,px in rgb.items():
        groups[px].append(key)
    aliases = {}
    unequal = {}
    def locate(key):
        rec = geometry[key]
        base = rec.get('key',key)
        path = run/'geometry'/base[:2]/(base+'.npz')
        with np.load(io.BytesIO(checked(path,rec['depth']))) as z:
            return z['depth'],float(z['f_px'])
    for keys in groups.values():
        first = min(keys)
        for key in keys:
            if key==first:
                continue
            if geometry[key]['depth']!=geometry[first]['depth']:
                a,fa = locate(first)
                b,fb = locate(key)
                if fa!=fb or not np.array_equal(a,b):
                    unequal[key] = dict(other=first,max_abs_depth=float(np.max(abs(a-b))),focal_diff=abs(fa-fb))
                    continue
            aliases[key] = first
    result = dict(geometry_seal=file_hash(run/'geometry_seal.json'),rgb_index=file_hash(run/'pixel_index.json'),
                  interchangeable_depth=aliases,distinct_payloads_for_equal_pixels=unequal,
                  physical_depth_maps=len({v.get('key',k) for k,v in geometry.items()}))
    save_new(run/'depth_aliases.json',result)
    return result


def audit_output(item,n):
    prob = item['probabilities']
    require(len(prob)==n and all(len(p)==n and all(math.isfinite(v) and 0<=v<=1 for v in p)
                and abs(sum(p)-1)<1e-5 for p in prob),'invalid aligned probability axis')
    totals = [sum(p[j] for p in prob) for j in range(n)]
    require(item['prediction']==max(range(n),key=totals.__getitem__),'pooled choice mismatch')
    require(item['rotations']==[max(range(n),key=p.__getitem__) for p in prob],'cyclic choice mismatch')


def blind_records(run,report):
    proto,_,rows = registered(report)
    population = [r for r in rows if (r['benchmark'],r['subset'])!=('MirrorQA','train')]
    receipts = {}
    for model in proto['models']:
        receipt_file = 'blind/'+model+'.receipt.json'
        receipt = json.loads((run/receipt_file).read_bytes())
        receipts[receipt_file] = file_hash(run/receipt_file)
        name = receipt['path']
        lines = checked(run/name,receipt['sha256']).splitlines()
        require(len(lines)==len(population),model+' evaluation denominator')
        counts = Counter()
        for row,line in zip(population,lines):
            rec = json.loads(line)
            require(rec['id']==row['id'],'row order/identity')
            dev = (row['benchmark'],row['subset'])==('MirrorQA','dev')
            methods = METHODS if dev else METHODS[:2]
            require(set(rec)=={'id',*methods,*(['derived'] if dev else [])},'held-out method boundary')
            for method in methods:
                audit_output(rec[method],len(row['options']))
                counts[method]+=1
            if dev:
                counts['derived']+=1
                for obs in rec['derived'].values():
                    audit_output(obs,2)
        require(dict(counts)==receipt['counts'],model+' record counts')
        receipts[name] = receipt['sha256']
    return receipts


def seal(run,report):
    files = blind_records(run,report)
    index_depth(run,report)
    for name in ('geometry_seal.json','supplement_seal.json','layouts.json','samples.json','device.json','pixel_audit.json','pixel_index.json','depth_aliases.json'):
        files[name] = file_hash(run/name)
    save_new(run/'blind/seal.json',dict(files=files,protocol=file_hash(report/'protocol.json'),
        population=file_hash(report/'protocol_eval_v3.json'),dev_gold_opened=False,
        heldout_gold_opened=False,fit_parameters=0))
    save_new(report/'blind_seal.json',json.loads((run/'blind/seal.json').read_bytes()))


def dev_gold(run,report,ids):
    receipt = json.loads(checked(run/'blind/seal.json',file_hash(report/'blind_seal.json')))
    require(all(receipt['files'].get(k)==v for k,v in blind_records(run,report).items()),'blind manifest mismatch')
    for name,sha in receipt['files'].items():
        require(file_hash(run/name)==sha,name)
    require(file_hash(report/'protocol_eval_v3.json')==receipt['population'] and
            file_hash(report/'protocol.json')==receipt['protocol'],'changed protocol')
    source = report.parents[1]/'data/annotations/native_official_v3'
    expected = json.loads((source/'manifest.json').read_bytes())['outputs']['val_gold.jsonl']
    answers = {}
    for line in checked(source/'val_gold.jsonl',expected).splitlines():
        r = json.loads(line)
        key = digest(('MirrorQA|dev|'+r['id']).encode())
        if key in ids:
            require(key not in answers,'duplicate dev label')
            answers[key] = ord(r['answer'])-65
    require(set(answers)==ids and len(answers)==556,'official dev population')
    return answers


def derived_answer(boxes,view):
    width,height = boxes['size']
    def offset(box):
        return (box[0]+box[2]-width)/2,(height-box[1]-box[3])/2
    x,y = offset(boxes['target'])
    if view=='Dev-Allo':
        u,v = offset(boxes['owner'])
        x = x*v-y*u
    return None if abs(x)<1e-9 else int(x>0)


def stats(values):
    return dict(correct=sum(values),total=len(values),accuracy=sum(values)/len(values) if values else None)


def paired_interval(changes,groups):
    """Resample source groups with all their dev questions as units."""
    import numpy as np
    grouped = defaultdict(list)
    for uid,difference in changes.items():
        grouped[groups[uid]].append(difference)
    both = np.array([(sum(grouped[g]),len(grouped[g])) for g in sorted(grouped)])
    indices = np.random.default_rng(20260920).integers(len(both),size=(2000,len(both)))
    draws = both[indices].sum(axis=1)
    low,high = np.percentile(draws[:,0]/draws[:,1],[2.5,97.5])
    return dict(delta=sum(changes.values())/len(changes),lower=float(low),upper=float(high),
                draws=2000,groups=len(both),seed=20260920)


def smoke_replay(s0):
    """Replay the audited S0 torso measurements, preserving their actual polarity."""
    from mirrorframe.orient_3d_local import fuse_pose_orientation
    raw = json.loads(checked(s0/'tool_3d_smoke.json','4da0280bb7ab8bced7960458a2eec4b4f111c14849272b28e417e9dac757bb33'))
    sigma = raw['objects'][0]['sigma_p'][2]
    joints = raw['keypoints']
    updated = fuse_pose_orientation(raw['oa'],joints,'human',sigma)
    cues = {}
    for name in ('shoulder','hip'):
        left,right = joints['left_'+name],joints['right_'+name]
        dx,dz = left['x']-right['x'],right['z']-left['z']
        span2 = dx*dx+dz*dz
        cues[name] = dict(dx=dx,dz=dz,w_z=span2/(span2+4*sigma**2),score=min(left['score'],right['score']))
    return dict(image_sha256=raw['image_sha256'],depth=raw['objects'][0]['p'][2],sigma_z=sigma,cues=cues,
                azimuth_deg=raw['oa']['azimuth_deg'],mean_deg=math.degrees(raw['oa']['mu_oa']),
                previous_deg=math.degrees(raw['fusion']['mu_fuse']),new_deg=math.degrees(updated['mu_fuse']),
                fused=updated,evidence_verified=False)


def diagnose(run,report):
    proto,_,rows = registered(report)
    dev = {r['id'] for r in rows if (r['benchmark'],r['subset'])==('MirrorQA','dev')}
    answers = dev_gold(run,report,dev)
    groups = {r['id']:r['source_group'] for r in rows if r['id'] in dev}
    layouts = json.loads((run/'layouts.json').read_bytes())
    metrics = {}
    for model in proto['models']:
        agg = defaultdict(list)
        strict = defaultdict(list)
        derived = defaultdict(list)
        gains = {}
        prediction_path = json.loads((run/'blind'/(model+'.receipt.json')).read_bytes())['path']
        for line in (run/prediction_path).open():
            r = json.loads(line)
            uid = r['id']
            if uid not in dev:
                continue
            for mode in METHODS:
                agg[mode].append(r[mode]['prediction']==answers[uid])
                strict[mode].append(all(i==answers[uid] for i in r[mode]['rotations']))
            gains[uid] = int(r[METHODS[2]]['prediction']==answers[uid])-int(r[METHODS[1]]['prediction']==answers[uid])
            for view,record in r['derived'].items():
                label = derived_answer(layouts[uid]['dev']['public_boxes'],view)
                if label is not None:
                    derived[view].append(record['prediction']==label)
        metrics[model] = dict(symbolic_and_direct={k:stats(v) for k,v in agg.items()},
                              all_rotations_correct={k:stats(v) for k,v in strict.items()},
                              box_derived={k:stats(v) for k,v in derived.items()},up_minus_det=paired_interval(gains,groups))
    geometry = defaultdict(list)
    bins = defaultdict(list)
    available = Counter()
    paired = Counter()
    fusion_delta = {}
    for uid,label in answers.items():
        meta = layouts[uid]
        raw,fused = meta['dev']['raw_index'],meta['UP-SymPL']['geometric_index']
        for name,pred in [('raw',raw),('fused',fused)]:
            geometry[name].append(pred==label)
            available[name] += pred is not None
        fusion_delta[uid] = int(fused==label)-int(raw==label)
        paired['raw_only'] += raw==label and fused!=label
        paired['fused_only'] += fused==label and raw!=label
        if fused is not None:
            m = meta['UP-SymPL']['m_proj']
            bins[min(9,int(10*m))].append((m,int(fused==label)))
        for name,view in meta['dev']['views'].items():
            y = derived_answer(meta['dev']['public_boxes'],name)
            if y is not None:
                geometry[name].append(view['geometric_index']==y)
    calibration = [dict(lower=k/10,upper=(k+1)/10,n=len(v),mean_margin=sum(m for m,_ in v)/len(v),
                        accuracy=sum(a for _,a in v)/len(v)) for k,v in sorted(bins.items())]
    result = dict(s0_pose_replay=smoke_replay(report.parent/'v3_s0_readiness'),models=metrics,geometry={k:stats(v) for k,v in geometry.items()},available=available,
                  fusion_changes=paired,fused_minus_raw=paired_interval(fusion_delta,groups),margin_bins=calibration,dev=556,
                  blind_seal=file_hash(run/'blind/seal.json'),heldout_gold_opened=False,
                  derived_labels='Deterministic functions of detector boxes, not human evidence.',
                  geo_endpoint='geometric_index; model tables report cyclic VLM readout of the same canvas')
    save_new(report/'dev_diagnostics.json',result)
    return result


def audit_design(report):
    """Resolve only public Parquet key/category columns to audit FlipEval membership."""
    import pyarrow.parquet as pq
    _,manifest,rows = registered(report)
    selected = {r['id'] for r in rows}
    public = inputs(report.parent/'v3_s0_readiness')
    by_id = {r['id']:r for r in public}
    flip = Counter()
    reached = set()
    for release,key in (('3DSRBench','index'),('HSSD','qid')):
        path = next((ASSETS/'raw'/release).rglob('*.parquet'))
        groups = defaultdict(set)
        for r in pq.read_table(path,columns=[key,'category']).to_pylist():
            native = r[key]
            uid = digest(f"3DSRBench|{r['category']}|{release}/{native}".encode())
            if uid in by_id:
                reached.add(uid)
                groups[native.removesuffix('-flip')].add(uid)
        for ids in groups.values():
            require(not ids.intersection(selected) or ids<=selected,'incomplete FlipEval pair')
            if ids<=selected:
                flip[len(ids)]+=1
    require(reached=={r['id'] for r in public if r['benchmark']=='3DSRBench'},'FlipEval source inventory')
    angles = defaultdict(set)
    for r in rows:
        if r['benchmark']=='COMFORT':
            angles[r['source_group'],r['subset']].add(manifest['comfort_angles'][r['id']])
    require(len(angles)==260 and all(v==set(range(0,360,30)) for v in angles.values()),'COMFORT coverage')
    p5 = [r for r in public if r['benchmark'].startswith('P5')]
    for r in p5:
        canonical = manifest['p5_aliases'].get(r['id'],r['id'])
        require(canonical in selected and all(r[k]==by_id[canonical][k] for k in
            ('subset','question','options','image_sha256')),'P5 identity')
    return dict(complete_flip_pairs=flip[2],official_unpaired_entries=flip[1],comfort_frame_trajectories=len(angles),
                p5_memberships=dict(Counter(r['benchmark'] for r in p5)),
                train_pixel_exclusions='S0 source-group-expanded exclusions applied before selection')


def recount(run,report):
    proto,manifest,rows = registered(report)
    images = {a['image_sha256'] for r in rows for a in [r,*r['extra_images']]}
    geometry = json.loads((run/'geometry_seal.json').read_bytes())
    require(set(geometry)==images,'per-image cache coverage')
    for key,hashes in geometry.items():
        for field,ext in [('depth','.npz'),('objects','.json')]:
            base = hashes.get('key',key)
            require(file_hash(run/'geometry'/base[:2]/(base+ext))==hashes[field],key+ext)
    extra = json.loads((run/'supplement_seal.json').read_bytes())
    for key,sha in extra.items():
        obj = json.loads(checked(run/'supplement'/(key+'.json'),sha))
        require(obj['base']==geometry[key]['objects'],'overlay base mismatch')
    layouts = json.loads((run/'layouts.json').read_bytes())
    require(set(layouts)==set(manifest['ids']),'layout coverage')
    for r in rows:
        dev_row = (r['benchmark'],r['subset'])==('MirrorQA','dev')
        require(('geometric_index' in layouts[r['id']]['UP-SymPL'])==dev_row,'geometry readout partition')
    for meta in layouts.values():
        for item in [meta['UP-SymPL'],meta['SymPL-Det'],*meta.get('dev',{}).get('views',{}).values()]:
            require(file_hash(run/item['path'])==item['sha256'],'layout checksum')
    samples = json.loads((run/'samples.json').read_bytes())
    require(len(samples)==12,'sample strata')
    (report/'samples').mkdir(exist_ok=True)
    for slot,sample in samples.items():
        name = slot+'.png'
        dest = report/'samples'/name
        data = checked(run/'samples'/name,sample['sha256'])
        if not dest.exists():
            with dest.open('xb') as stream:
                stream.write(data)
        require(file_hash(dest)==sample['sha256'],'sample mismatch')
    dev = {r['id'] for r in rows if (r['benchmark'],r['subset'])==('MirrorQA','dev')}
    y = dev_gold(run,report,dev)
    reported = json.loads((report/'dev_diagnostics.json').read_bytes())
    scores = {}
    for model in proto['models']:
        axis = {}
        prediction_path = json.loads((run/'blind'/(model+'.receipt.json')).read_bytes())['path']
        for r in map(json.loads,(run/prediction_path).open()):
            if r['id'] in y:
                axis[r['id']] = r
        for method in METHODS:
            wins = 0
            circular = 0
            for uid,answer in y.items():
                logits = axis[uid][method]['probabilities']
                totals = list(map(sum,zip(*logits)))
                wins += totals.index(max(totals))==answer
                circular += all(a.index(max(a))==answer for a in logits)
            summary = reported['models'][model]
            require((wins,circular)==(summary['symbolic_and_direct'][method]['correct'],
                    summary['all_rotations_correct'][method]['correct']),'dev independent score')
            scores[model+'/'+method] = dict(correct=wins,all_rotations=circular,total=len(y))
    geo = {'raw':0,'fused':0}
    for uid,answer in y.items():
        geo['raw'] += layouts[uid]['dev']['raw_index']==answer
        geo['fused'] += layouts[uid]['UP-SymPL']['geometric_index']==answer
    for k,n in geo.items():
        require(reported['geometry'][k]['correct']==n and reported['geometry'][k]['total']==len(y),k+' geometry')
    bins = Counter((r['benchmark'],r['subset']) for r in rows)
    require(sum(bins.values())==12152,'evaluation population')
    quality = defaultdict(Counter)
    for r in rows:
        quality[r['benchmark']].update(layouts[r['id']]['UP-SymPL']['flags'])
    result = dict(quality_flags_by_benchmark=quality,ids=len(rows),images=len(images),layouts=2*len(rows),p5_aliases=len(manifest['p5_aliases']),
                  design=audit_design(report),pixel_audit=pixels(run,report),public_counts={'/'.join(k):v for k,v in sorted(bins.items())},model_scores=scores,
                  geometric_correct=geo,sample_plates=len(samples),overlay_images=len(extra),gold_partition='MirrorQA/dev only')
    save_new(report/'independent_recount.json',result)


def release(run,report):
    """Bind independently verified scores, full test log and physical jobs to the report."""
    import re
    if (report/'seal.json').exists():
        prior = json.loads((report/'seal.json').read_bytes())
        require(prior['run']==str(run),'different release run')
        for name,sha in prior['files'].items():
            require(file_hash(report/name)==sha,'published file changed: '+name)
        return
    checks = json.loads((report/'independent_recount.json').read_bytes())
    dev = json.loads((report/'dev_diagnostics.json').read_bytes())
    blind = json.loads(checked(run/'blind/seal.json',file_hash(report/'blind_seal.json')))
    require(dev['blind_seal']==file_hash(run/'blind/seal.json'),'dev seal mismatch')
    log = (report/'unittest.log').read_text()
    n = re.search(r'^Ran (\d+) tests? in [^\n]+\n\s*OK\s*$',log,re.M)
    require(n and int(n[1])>=620,'full test suite did not pass')
    for name,sha in blind['files'].items():
        require(file_hash(run/name)==sha,'blind receipt changed before release')
    jobs = json.loads((run/'s1_jobs.json').read_bytes())
    physical = {}
    for mode,job in jobs.items():
        folder = Path('/root/nas/experiments/gpuq')/job
        worker = json.loads((folder/'worker-status.json').read_bytes())
        source = json.loads((folder/'source.json').read_bytes())
        require(worker['state']=='succeeded' and worker['exit_code']==0,job)
        physical[mode] = dict(job=job,source_commit=source['commit'],source_manifest=file_hash(folder/'source.json'),
                              worker=file_hash(folder/'worker-status.json'),host=worker['host'],
                              device=worker['gpu_uuids'],started=worker['started'],finished=worker['finished'])
    table = ['## MirrorQA dev 实测','',
        '| 模型 | Direct-Cyclic | SymPL-Det | UP-SymPL 画布 | UP − Det（95% 配对区间） |',
        '|---|---:|---:|---:|---:|']
    for model,metrics in dev['models'].items():
        vals = [metrics['symbolic_and_direct'][m] for m in METHODS]
        ci = metrics['up_minus_det']
        table.append('| '+model+' | '+' | '.join(f"{v['correct']}/556 ({v['accuracy']:.2%})" for v in vals)+
            f" | {100*ci['delta']:+.2f} pp [{100*ci['lower']:+.2f}, {100*ci['upper']:+.2f}] |")
    raw,fused = dev['geometry']['raw'],dev['geometry']['fused']
    table.extend(['',f"同候选几何直接读出使用 raw OA 时为 {raw['correct']}/556，使用姿态融合时为 {fused['correct']}/556。"+
                  f"融合独对 {dev['fusion_changes']['fused_only']} 道，raw OA 独对 {dev['fusion_changes']['raw_only']} 道。"+
                  '缺失计入总分母。详细几何可用率、边际分箱、全旋转正确数和框派生诊断见[开发集结果](dev_diagnostics.json)。',
                  '',f"完整验证包括 {checks['images']:,} 份深度图与逐图后验、{checks['layouts']:,} 张正式画布和 12 份真实样张。"+
                  '逐基准质量标志、公共分母与逐模型独立计数见[复算回执](independent_recount.json)。',
                  '',f"NAS 运行目录为 `{run}`。全量 unittest 通过 {n[1]} 项。"])
    smoke = dev['s0_pose_replay']
    table.extend(['',f"S0 实测数值重放：肩部 dx={smoke['cues']['shoulder']['dx']:.3f} m，"+
                  f"髋部 dx={smoke['cues']['hip']['dx']:.3f} m，框深度 σ={smoke['sigma_z']:.3f} m。"+
                  f"原融合 {smoke['previous_deg']:.2f}°，本轮 {smoke['new_deg']:.2f}°。"+
                  f"OA 峰值 {smoke['azimuth_deg']}°，圆均值 {smoke['mean_deg']:.2f}°。该图没有独立姿态真值。"])
    doc = report/'README.md'
    base = doc.read_text().split('\n## MirrorQA dev 实测\n')[0].rstrip()
    doc.write_text(base+'\n\n'+'\n'.join(table)+'\n')
    files = {str(f.relative_to(report)):file_hash(f) for f in sorted(report.rglob('*'))
             if f.is_file() and f.name!='seal.json'}
    save_new(report/'seal.json',dict(stage='S1',status='complete',run=str(run),gpu_jobs=physical,
                  files=files,samples=json.loads((run/'samples.json').read_bytes()),
                  blind=file_hash(run/'blind/seal.json'),remote_assets=blind['files'],
                  dev_only=True,external_gold_opened=False,evidence_verified=False,unittest=int(n[1])))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['pixels','seal','diagnose','recount','release'])
    p.add_argument('run',type=Path)
    p.add_argument('report',type=Path)
    args = p.parse_args()
    {'pixels':pixels,'seal':seal,'diagnose':diagnose,'recount':recount,'release':release}[args.action](args.run,args.report)
