"""Seal all public R2 rows, or grade the verified seal against official labels.

Usage: v2_r2_evaluate.py seal|grade RUN. Grade writes per-item comparisons and
source-group paired confidence intervals for each seed, family and model.
"""
import csv
import io
import json
from pathlib import Path
import sys
import numpy as np
from v2_r2_collect import ROOT, FROZEN, read, checked, save, sha
from v2_r2_forward import P1

SEEDS = ('20261125','20261126','20261127')
SIZES = ('4B','9B')
COUNTS = dict(train=2247,dev=556,test=1107)
BASE = ROOT/'reports/paper_p1_baselines'
R1 = ROOT/'artifacts/runs/v2_r1_20261213T123927Z_pengxingchen-91'
R1_SHA = '539dc02c41e0a9b3d941bcbde7ce4b890a8604ea1e848fec87816a043811bf0f'


def inventory(run):
    files = {name:sha(run/name) for name in ('calibration.json','identity.json','smoke.json')}
    for split,n in COUNTS.items():
        source = FROZEN/(split+'.json')
        checked(source,read(ROOT/'reports/paper_p0_readiness/P0_readiness.json')['splits'][split]['sha256'])
        items = read(source)
        obs = run/split/'observations.jsonl'
        checked(obs,read(obs.parent/'observations_manifest.json')['sha256'])
        ids = set()
        for rec,it in zip(map(json.loads,obs.read_bytes().splitlines()),items,strict=True):
            if (rec['id']!=it['id'] or rec['image_sha256']!=it['image_sha256'] or
                rec['public_question']!=it['question'] or rec['api_calls'] or rec['format_errors']):
                raise ValueError('Invalid observation binding')
            ids.add(rec['id'])
        if len(ids)!=n:
            raise ValueError('Incomplete split')
        files[str(obs.relative_to(run))] = sha(obs)
        for size in SIZES:
            for seed in SEEDS:
                path = run/'blind'/size/seed/split/'rows.jsonl'
                checked(path,read(path.parent/'manifest.json')['sha256'])
                for row,it in zip(map(json.loads,path.read_bytes().splitlines()),items,strict=True):
                    k = len(it['options'])
                    z = np.asarray(row['logits'])
                    if (row['id']!=it['id'] or z.shape!=(k,k) or not np.isfinite(z).all()
                        or len(row['predictions'])!=k or any(v not in range(k) for v in row['predictions'])):
                        raise ValueError('Invalid cyclic record')
                files[str(path.relative_to(run))] = sha(path)
    return files


def metrics(records):
    results = {}
    for family in ('all','human2','animal2','animal4'):
        sub = [r for r in records if family=='all' or r['family']==family]
        groups, idx = np.unique([r['source_group'] for r in sub],return_inverse=True)
        weights = np.random.default_rng(20260920).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)
        den = weights@np.bincount(idx)
        scores = {}
        for metric in ('Vanilla','Circular'):
            hits = {arm:np.array([all(i==r['y'] for i in (r['arms'][arm][:1] if metric=='Vanilla'
                       else r['arms'][arm])) for r in sub],dtype=int) for arm in sub[0]['arms']}
            scores[metric] = {}
            for arm,vec in hits.items():
                d = hits['FrameGuard-Local-R2']-vec
                samples = weights@np.bincount(idx,weights=d)/den
                scores[metric][arm] = dict(hits=int(sum(vec)),accuracy=float(vec.mean()),delta=float(d.mean()),wrong_to_right=int(sum(d>0)),
                    right_to_wrong=int(sum(d<0)),delta_ci95=np.quantile(samples,[.025,.975]).tolist())
        probes = [r['uncached_sample_seconds'] for r in sub if r.get('uncached_sample_seconds') is not None]
        results[family] = dict(n=len(sub),uncached_sample_n=len(probes),
                               uncached_sample_mean_s=float(np.mean(probes)) if probes else None,mean_observation_and_readout_s=float(np.mean([r['seconds'] for r in sub])),
                               scores=scores)
    return results


def grade(run):
    seal = run/'blind/seal.json'
    if read(seal)!=inventory(run):
        raise ValueError('Blind seal mismatch')
    checked(BASE/"questions.tsv",read(BASE/"manifest.json")["files"]["questions.tsv"])
    table = list(csv.DictReader(io.StringIO((BASE/'questions.tsv').read_text()),delimiter='\t'))
    checked(R1/'blind/seal.json',R1_SHA)
    audit = read(ROOT/'reports/paper_p4_scale_9b/audit.json')
    stats = {}
    for split in ('dev','test'):
        gold = ROOT/'data/annotations/native_official_v3'/({'dev':'val','test':'test'}[split]+'_gold.jsonl')
        checked(gold,read(gold.parent/'manifest.json')['outputs'][gold.name])
        labels = {r['id']:r for r in map(json.loads,gold.read_bytes().splitlines())}
        for seed in SEEDS:
            refs = {}
            for row in table:
                arm = row['arm']
                if row['split']==split and row['seed']==seed and arm in (
                    'Gemini-3.8-flash','GPT-4.1 (exact option)','Pure-Local','SFT-Single','SFT-Cyclic'):
                    refs.setdefault(row['id'],{})[arm] = list(map(int,row['rotation_predictions'].split(',')))
            for size in SIZES:
                key = f'{split}/{size}/{seed}'
                hybrid = 'blind/'+key+'.json'
                checked(R1/hybrid,read(R1/'blind/seal.json')['files'][hybrid])
                r1 = {r['id']:r['predictions']['FrameGuard-R1'] for r in read(R1/hybrid)}
                base9 = {}
                if size=='9B':
                    folder = Path(audit['run'])/'blind'/split
                    checked(folder/'seal.json',audit['blind'][split])
                    p = folder/(seed+'.json')
                    checked(p,read(folder/'seal.json')[seed])
                    base9 = {r['id']:{k:r['predictions'][k] for k in ('SFT-Single','SFT-Cyclic')} for r in read(p)}
                records = []
                bank = run/'blind'/size/seed/split/'rows.jsonl'
                for it,r in zip(read(FROZEN/(split+'.json')),map(json.loads,bank.read_bytes().splitlines()),strict=True):
                    i = it['id']
                    arms = dict(refs[i],**base9.get(i,{}))
                    arms.update({'FrameGuard-Hybrid-R1':r1[i],'FrameGuard-Local-R2':r['predictions']})
                    records.append(dict(id=i,family=labels[i]['family'],source_group=it['source_group'],
                        y='ABCD'.index(labels[i]['answer']),arms=arms,uncached_sample_seconds=r['uncached_sample_seconds'],seconds=r['readout_seconds']+r['observation_seconds']))
                dest = run/'scored'/key
                dest.mkdir(parents=True)
                save(dest/'records.json',records)
                stats[key] = metrics(records)
    means = {}
    for split in ('dev','test'):
        for size in SIZES:
            pooled = []
            for seed in SEEDS:
                pooled.extend(read(run/'scored'/split/size/seed/'records.json'))
            means[f'{split}/{size}'] = metrics(pooled)
    save(run/'metrics.json',dict(blind_sha256=sha(seal),results=stats,three_seed_means=means,
         api_calls=0,format_errors=0,observations=sum(COUNTS.values())))


if __name__=='__main__':
    mode, path = sys.argv[1:]
    run = Path(path)
    if mode=='seal':
        save(run/'blind/seal.json',inventory(run))
    elif mode=='grade':
        grade(run)
    else:
        raise ValueError(mode)
