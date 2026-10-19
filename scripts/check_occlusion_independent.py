#!/usr/bin/env python
"""Independently audit fixed-A occlusion pixels, run identity and raw scores.

Usage: python scripts/check_occlusion_independent.py --root CHECKOUT --out NEW_JSON
Reads frozen labels, geometry, original/derived images, completed raw and report;
writes an audit JSON only after all checks pass. No model loading or inference.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import socket

import numpy as np
from PIL import Image


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s]


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def unique(records, key='sample_id'):
    result={r[key]:r for r in records}
    assert len(result)==len(records), 'duplicate '+key
    return result


class ObjectPairs(list):
    """Differentiate a JSON object from array while retaining duplicate keys."""


def answer(record):
    try:
        obj=json.loads(record['raw']['text'],object_pairs_hook=ObjectPairs)
        if isinstance(obj,ObjectPairs) and len(obj)==1 and obj[0][0]=='semantic_answer' and obj[0][1] in ('left','right','unknown'):
            return obj[0][1]
    except (ValueError,TypeError,IndexError):
        pass
    return None


def cluster_interval(items):
    groups={}
    for source,value in items:
        old,n=groups.get(source,(0,0));groups[source]=(old+value,n+1)
    values=list(groups.values());assert values
    rng=random.Random(20260920);estimates=[]
    for _ in range(2000):
        total=n=0
        for _ in values:
            value,size=values[rng.randrange(len(values))];total+=value;n+=size
        estimates.append(total/n)
    estimates.sort();return [estimates[50],estimates[1950]]


def pairs(gold):
    result=defaultdict(list)
    for r in gold:result[r['pair_id']].append(r)
    assert all(len(v)==2 and {r['frame'] for r in v}=={'body','screen'} and len({r['source_group'] for r in v})==1 for v in result.values())
    return result


def score(gold,pred):
    assert {r['sample_id'] for r in gold}==set(pred)
    outcomes={r['sample_id']:int(answer(pred[r['sample_id']])==r['semantic_answer']) for r in gold}
    grouped=pairs(gold)
    pair_out={pid:int(all(outcomes[r['sample_id']] for r in members)) for pid,members in grouped.items()}
    distribution={f:dict(Counter(str(answer(pred[r['sample_id']])) for r in gold if r['frame']==f)) for f in ('body','screen')}
    return dict(n=len(gold),correct=sum(outcomes.values()),pair_n=len(grouped),pair_correct=sum(pair_out.values()),
        accuracy=sum(outcomes.values())/len(gold),pair_accuracy=sum(pair_out.values())/len(grouped),
        accuracy_ci95=cluster_interval([(r['source_group'],outcomes[r['sample_id']]) for r in gold]),
        pair_ci95=cluster_interval([(v[0]['source_group'],pair_out[p]) for p,v in grouped.items()]),
        side_recall={f:{s:dict(n=sum(r['frame']==f and r['semantic_answer']==s for r in gold),correct=sum(r['frame']==f and r['semantic_answer']==s and outcomes[r['sample_id']] for r in gold)) for s in ('left','right')} for f in ('body','screen')},
        prediction_distribution=distribution,
        frames={f:dict(n=sum(r['frame']==f for r in gold),accuracy=sum(outcomes[r['sample_id']] for r in gold if r['frame']==f)/sum(r['frame']==f for r in gold),ci95=cluster_interval([(r['source_group'],outcomes[r['sample_id']]) for r in gold if r['frame']==f])) for f in ('body','screen')}),outcomes


def changes(items):
    counts=Counter((a,b) for _,_,a,b in items)
    return dict(wrong_to_right=counts[0,1],right_to_wrong=counts[1,0],both_wrong=counts[0,0],both_right=counts[1,1],
        net_accuracy_change=sum(b-a for _,_,a,b in items)/len(items),net_change_ci95=cluster_interval([(s,b-a) for _,s,a,b in items]))


def transition(gold,before,after):
    result=changes([(r['sample_id'],r['source_group'],before[r['sample_id']],after[r['sample_id']]) for r in gold])
    result['cases']=[dict(sample_id=r['sample_id'],change='correction' if after[r['sample_id']] else 'harm') for r in gold if before[r['sample_id']]!=after[r['sample_id']]]
    result['pairs']=changes([(p,v[0]['source_group'],int(all(before[r['sample_id']] for r in v)),int(all(after[r['sample_id']] for r in v))) for p,v in pairs(gold).items()])
    result['frames']={f:{**changes([(r['sample_id'],r['source_group'],before[r['sample_id']],after[r['sample_id']]) for r in gold if r['frame']==f]),'cases':[c for c in result['cases'] if next(r['frame'] for r in gold if r['sample_id']==c['sample_id'])==f]} for f in ('body','screen')}
    return result


def subset_equal(actual,saved):
    """Every independently recomputed field must equal the published field."""
    for k,v in actual.items():
        if isinstance(v,dict):subset_equal(v,saved[k])
        elif isinstance(v,float):assert math.isclose(v,saved[k],rel_tol=1e-12,abs_tol=1e-12),(k,v,saved[k])
        else:assert v==saved[k],(k,v,saved[k])


def check_geometry(geometry,gold):
    checks=0;counts=Counter();original_cache={}
    for g in geometry:
        members=gold[g['pair_id']];r=members[0]
        assert all(m['image']==r['image'] and m['target_box']==r['target_box'] and m['owner_box']==r['owner_box'] for m in members)
        assert g['source_group']==r['source_group']
        assert digest(g['original'])==g['original_sha256']
        with Image.open(g['original']) as im:
            assert list(im.size)==g['size'] and im.getexif().get(274)==g['exif_orientation']
            original=np.array(im.convert('RGB'))
        original_cache[g['pair_id']]=g['original_sha256']
        width,height=g['size']
        for field in ('target','owner'):
            box=r[field+'_box'];assert 0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height
            expected=[math.floor(box[0]),math.floor(box[1]),math.ceil(box[2]),math.ceil(box[3])]
            assert g[field]==expected
        target,owner=g['target'],g['owner'];w,h=target[2]-target[0],target[3]-target[1]
        # Independent vectorized full-grid enumeration, not the generator's intervals.
        ys=np.arange(height-h+1)[:,None];xs=np.arange(width-w+1)[None,:]
        valid=np.ones((height-h+1,width-w+1),dtype=bool)
        for box in (target,owner):valid &= ~((xs<box[2]) & (xs+w>box[0]) & (ys<box[3]) & (ys+h>box[1]))
        flat=np.flatnonzero(valid);assert (len(flat)>0)==(g['status']=='available')
        assert g['mask_pixels']==w*h
        if len(flat):
            seed=int(hashlib.sha256(f"20260920:{g['pair_id']}".encode()).hexdigest(),16)
            selected=int(flat[random.Random(seed).randrange(len(flat))]);y,x=divmod(selected,width-w+1)
            assert g['background']==[x,y,x+w,y+h]
        else:assert g['status']=='no_background' and g['background'] is None and g['views']=={}
        for group,v in g['views'].items():
            assert group in ('TARGET','BACKGROUND') and digest(v['path'])==v['sha256']
            box=target if group=='TARGET' else g['background'];expected=original.copy();expected[box[1]:box[3],box[0]:box[2],:]=128
            with Image.open(v['path']) as im:assert im.mode=='RGB' and np.array_equal(np.array(im),expected)
            checks+=1
        counts[g['split']+'/'+g['status']]+=1
    assert checks==272 and len(original_cache)==473
    return dict(counts=dict(counts),pixel_checks=checks,all_integer_placements_independently_enumerated=True)


def audit(root):
    base=root/'artifacts/occlusion_v1';old=root/'artifacts/identity_ablation_v1';p=read(base/'protocol.json')
    def resolve(path):
        path=Path(path);return path if path.is_absolute() else root/path
    for name,h in p['source_sha256'].items():assert digest(root/'src/mirrorframe'/name)==h,name
    for path,h in p['inputs_sha256'].items():assert digest(resolve(path))==h,path
    for path,h in p['adapter_sha256'].items():assert digest(resolve(path))==h,path
    assert p['max_pixels']==262144 and p['max_new_tokens']==256 and p['do_sample'] is False and p['fill']==[128]*3
    assert p['evidence_verified'] is False
    main=rows(root/'data/annotations/assisted_reviewed_v3/pairs.jsonl');reserve=rows(root/'data/annotations/assisted_reviewed_v3/reserve_pairs.jsonl')
    allgold=unique(main+reserve);allpairs=pairs(main+reserve)
    sets=dict(calibration=[r for r in reserve if r['split']=='train'],dev_old=[r for r in main if r['split']=='dev'],dev_new=[r for r in reserve if r['split']=='dev'])
    sets['dev']=sets['dev_old']+sets['dev_new'];gold=unique(sets['calibration']+sets['dev'])
    train_sources={r['source_group'] for r in main if r['split']=='train'}
    assert not train_sources & {r['source_group'] for r in gold.values()}
    geometry=rows(base/'geometry.jsonl');geo=unique(geometry,'pair_id');assert set(geo)==set(allpairs)
    geometry_audit=check_geometry(geometry,allpairs)
    inputs=unique(rows(base/'eval_inputs.jsonl'));assert set(inputs)==set(gold) and len(inputs)==306
    valid={sid for sid,v in inputs.items() if v['status']=='available'}
    assert len(valid)==268 and len({gold[s]['pair_id'] for s in set(gold)-valid})==19
    oldprotocol=read(old/'protocol.json');oldindex=read(old/'evaluation_A.json');training=read(old/'training_A.json')
    baseline_run=Path(p['baseline_run']);bcfg=read(baseline_run/'config.json')
    assert digest(baseline_run/'config.json')==p['baseline_config_sha256']
    assert bcfg['group']=='A' and bcfg['training']==training and bcfg['protocol_sha256']==digest(old/'protocol.json')
    assert oldindex['status']=='complete' and oldindex['records']==306
    assert digest(baseline_run/'predictions.jsonl')==oldindex['raw_sha256']==digest(old/'results/predictions_A.jsonl')
    assert p['model']==oldprotocol['model'] and p['model_download']==oldprotocol['model_download']
    assert p['model_weight_metadata']==oldprotocol['provenance']['weight_files']
    assert p['adapter'].endswith(training['path']+'/adapter')
    for name,h in training['adapter_sha256'].items():
        path=Path(p['adapter']).parent/name;assert digest(path)==h and p['adapter_sha256'][str(path)]==h
    pred={'C0':unique(rows(old/'results/predictions_A.jsonl'))};assert set(pred['C0'])==set(gold)
    for sid,item in inputs.items():
        g=geo[gold[sid]['pair_id']];assert item['pair_id']==g['pair_id'] and item['status']==g['status'] and item['views']==g['views']
        assert item['question']==gold[sid]['question'] and item['original']==g['original'] and item['original_sha256']==g['original_sha256']
        assert hashlib.sha256(item['prompt'].encode()).hexdigest()==item['prompt_sha256']
        c=pred['C0'][sid];assert c['model_input']==dict(question=gold[sid]['question'],observations={})
        assert c['image_path']==item['original'] and c['image_sha256']==item['original_sha256'] and c['prompt_sha256']==item['prompt_sha256']
        assert answer(c)==c['semantic_answer'] and c['group']=='A'
    index=read(base/'evaluation.json');run=resolve(index['path']);cfg=read(run/'config.json')
    assert index['status']=='complete' and index['records']==536 and read(run/'status.json')==index
    assert cfg['protocol_sha256']==digest(base/'protocol.json') and cfg['protocol']==p and cfg['smoke'] is False
    provenance=cfg['provenance'];assert provenance['cuda_visible_devices']==p['gpu_uuid']
    for name,h in provenance['source_sha256'].items():assert digest(run/'source_snapshot'/name)==h,name
    for name,h in p['source_sha256'].items():assert provenance['source_sha256'][name]==h,name
    for field in ('packages','model_metadata_sha256','weight_files'):
        assert provenance[field]==bcfg['provenance'][field],field
    for name,h in provenance['model_metadata_sha256'].items():assert digest(Path(p['model'])/name)==h
    raw=rows(run/'predictions.jsonl');assert len(raw)==536 and digest(run/'predictions.jsonl')==index['raw_sha256']
    assert {r['group'] for r in raw}=={'TARGET','BACKGROUND'}
    for group in ('TARGET','BACKGROUND'):
        pred[group]=unique([r for r in raw if r['group']==group]);assert set(pred[group])==valid
        for sid,r in pred[group].items():
            item=inputs[sid];view=item['views'][group];assert r['split']==item['split']
            assert r['model_input']==dict(question=gold[sid]['question'],observations={})
            assert r['image_path']==view['path'] and r['image_sha256']==view['sha256'] and r['prompt_sha256']==item['prompt_sha256']
            assert answer(r)==r['semantic_answer']
            for key in ('input_tokens','visual_tokens'):assert r['raw'][key]==pred['C0'][sid]['raw'][key]
            assert 0<r['raw']['generated_tokens']<=p['max_new_tokens'] and isinstance(r['raw']['text'],str)
        assert unique(rows(base/f'results/predictions_{group}.jsonl'))==pred[group]
    assert unique(rows(base/'results/predictions_C0.jsonl'))==pred['C0']
    saved=read(base/'results/metrics.json');counts={};transitions={}
    for split,truth in sets.items():
        full,_=score(truth,{r['sample_id']:pred['C0'][r['sample_id']] for r in truth})
        subset_equal(full,saved['coverage'][split]['C0_full'])
        selected=[r for r in truth if r['sample_id'] in valid]
        assert saved['coverage'][split]['total_questions']==len(truth) and saved['coverage'][split]['available_questions']==len(selected)
        assert saved['coverage'][split]['unavailable_reasons']==dict(Counter(inputs[r['sample_id']]['status'] for r in truth if r['sample_id'] not in valid))
        outcomes={};counts[split]={'C0_full':full}
        for group in pred:
            m,o=score(selected,{r['sample_id']:pred[group][r['sample_id']] for r in selected});outcomes[group]=o
            subset_equal(m,saved['matched'][split][group]);counts[split][group]=m
        transitions[split]={}
        for a,b in [('C0','TARGET'),('C0','BACKGROUND'),('TARGET','BACKGROUND')]:
            c=transition(selected,outcomes[a],outcomes[b]);subset_equal(c,saved['comparisons'][split][a+'__'+b]);transitions[split][a+'__'+b]=c
    assert saved['evidence_verified'] is False
    for name,h in read(base/'results/manifest.json')['files'].items():assert digest(resolve(name))==h,name
    for group in ('TARGET','BACKGROUND'):
        v=list(pred[group].values());cost=dict(records=len(v),input_tokens=sum(r['raw']['input_tokens'] for r in v),visual_tokens=sum(r['raw']['visual_tokens'] for r in v),generated_tokens=sum(r['raw']['generated_tokens'] for r in v),component_seconds=sum(r['raw']['elapsed_seconds'] for r in v),peak_gpu_bytes=max(r['raw']['peak_gpu_bytes'] for r in v))
        subset_equal(cost,saved['costs'][group])
    return dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),host=socket.gethostname(),evidence_verified=False,
        original_raw=306,new_raw=536,matched_questions=268,unavailable_pairs=19,geometry=geometry_audit,
        counts=counts,comparisons=transitions,protocol_sha256=digest(base/'protocol.json'),new_raw_sha256=index['raw_sha256'],baseline_raw_sha256=oldindex['raw_sha256'],
        source_snapshot_verified=True,baseline_identity_verified=True,raw_records_unmodified=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.out.exists():raise FileExistsError('preserve previous audit')
    result=audit(args.root.resolve())
    with args.out.open('x') as stream:json.dump(result,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print(json.dumps(dict(status=result['status'],raw=842,matched_questions=268,pixel_checks=result['geometry']['pixel_checks'])))
