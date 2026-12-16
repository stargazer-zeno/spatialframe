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
from pathlib import Path

from v3_s1_extract_and_baseline import checked,digest,inputs,save_new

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
        name = 'blind/'+model+'.jsonl'
        receipt = json.loads((run/'blind'/(model+'.receipt.json')).read_bytes())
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
    for name in ('geometry_seal.json','supplement_seal.json','layouts.json','samples.json','device.json'):
        files[name] = file_hash(run/name)
    save_new(run/'blind/seal.json',dict(files=files,protocol=file_hash(report/'protocol.json'),
        population=file_hash(report/'protocol_eval_v3.json'),dev_gold_opened=False,
        heldout_gold_opened=False,fit_parameters=0))


def dev_gold(run,report,ids):
    receipt = json.loads((run/'blind/seal.json').read_bytes())
    require(receipt['files']=={**receipt['files'],**blind_records(run,report)},'blind manifest mismatch')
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


def diagnose(run,report):
    proto,_,rows = registered(report)
    dev = {r['id'] for r in rows if (r['benchmark'],r['subset'])==('MirrorQA','dev')}
    answers = dev_gold(run,report,dev)
    layouts = json.loads((run/'layouts.json').read_bytes())
    metrics = {}
    for model in proto['models']:
        agg = defaultdict(list)
        strict = defaultdict(list)
        derived = defaultdict(list)
        for line in (run/'blind'/(model+'.jsonl')).open():
            r = json.loads(line)
            uid = r['id']
            if uid not in dev:
                continue
            for mode in METHODS:
                agg[mode].append(r[mode]['prediction']==answers[uid])
                strict[mode].append(all(i==answers[uid] for i in r[mode]['rotations']))
            for view,record in r['derived'].items():
                label = derived_answer(layouts[uid]['dev']['public_boxes'],view)
                if label is not None:
                    derived[view].append(record['prediction']==label)
        metrics[model] = dict(symbolic_and_direct={k:stats(v) for k,v in agg.items()},
                              all_rotations_correct={k:stats(v) for k,v in strict.items()},
                              box_derived={k:stats(v) for k,v in derived.items()})
    geometry = defaultdict(list)
    bins = defaultdict(list)
    available = Counter()
    paired = Counter()
    for uid,label in answers.items():
        meta = layouts[uid]
        raw,fused = meta['dev']['raw_index'],meta['UP-SymPL']['geometric_index']
        for name,pred in [('raw',raw),('fused',fused)]:
            geometry[name].append(pred==label)
            available[name] += pred is not None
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
    result = dict(models=metrics,geometry={k:stats(v) for k,v in geometry.items()},available=available,
                  fusion_changes=paired,margin_bins=calibration,dev=556,
                  blind_seal=file_hash(run/'blind/seal.json'),heldout_gold_opened=False,
                  derived_labels='Deterministic functions of detector boxes, not human evidence.',
                  geo_endpoint='geometric_index; model tables report cyclic VLM readout of the same canvas')
    save_new(report/'dev_diagnostics.json',result)
    return result


def recount(run,report):
    proto,manifest,rows = registered(report)
    images = {a['image_sha256'] for r in rows for a in [r,*r['extra_images']]}
    geometry = json.loads((run/'geometry_seal.json').read_bytes())
    require(set(geometry)==images,'per-image cache coverage')
    for key,hashes in geometry.items():
        for field,ext in [('depth','.npz'),('objects','.json')]:
            require(file_hash(run/'geometry'/key[:2]/(key+ext))==hashes[field],key+ext)
    extra = json.loads((run/'supplement_seal.json').read_bytes())
    for key,sha in extra.items():
        obj = json.loads(checked(run/'supplement'/(key+'.json'),sha))
        require(obj['base']==geometry[key]['objects'],'overlay base mismatch')
    layouts = json.loads((run/'layouts.json').read_bytes())
    require(set(layouts)==set(manifest['ids']),'layout coverage')
    for meta in layouts.values():
        for item in [meta['UP-SymPL'],meta['SymPL-Det'],*meta.get('dev',{}).get('views',{}).values()]:
            require(file_hash(run/item['path'])==item['sha256'],'layout checksum')
    samples = json.loads((run/'samples.json').read_bytes())
    require(len(samples)==12,'sample strata')
    for slot,sample in samples.items():
        require(file_hash(report/'samples'/(slot+'.png'))==sample['sha256'],'sample mismatch')
    dev = {r['id'] for r in rows if (r['benchmark'],r['subset'])==('MirrorQA','dev')}
    y = dev_gold(run,report,dev)
    reported = json.loads((report/'dev_diagnostics.json').read_bytes())
    scores = {}
    for model in proto['models']:
        axis = {}
        for r in map(json.loads,(run/'blind'/(model+'.jsonl')).open()):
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
    bins = Counter((r['benchmark'],r['subset']) for r in rows)
    require(sum(bins.values())==12152,'evaluation population')
    result = dict(ids=len(rows),images=len(images),layouts=2*len(rows),p5_aliases=len(manifest['p5_aliases']),
                  public_counts={'/'.join(k):v for k,v in sorted(bins.items())},model_scores=scores,
                  sample_plates=len(samples),overlay_images=len(extra),gold_partition='MirrorQA/dev only')
    save_new(report/'independent_recount.json',result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['seal','diagnose','recount'])
    p.add_argument('run',type=Path)
    p.add_argument('report',type=Path)
    args = p.parse_args()
    {'seal':seal,'diagnose':diagnose,'recount':recount}[args.action](args.run,args.report)
