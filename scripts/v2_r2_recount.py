"""Independently recount R2 hit and transition counts from sealed model predictions.

Usage: v2_r2_recount.py RUN. Verify the blind digest, item and gold axes and
the reported per-family counts before writing the independent receipt.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def recount(run):
    def load(p):
        return json.loads(p.read_bytes())
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    seal = run/'blind/seal.json'
    bindings = load(seal)
    summary = load(run/'metrics.json')
    if summary['blind_sha256']!=digest(seal):
        raise ValueError('Different scored seal')
    for name,h in bindings.items():
        if digest(run/name)!=h:
            raise ValueError(name)
    root = Path(__file__).resolve().parents[1]
    p1 = root/'reports/paper_p1_baselines/questions.tsv'
    if digest(p1)!=load(p1.parent/'manifest.json')['files'][p1.name]:
        raise ValueError('Historical comparison table mismatch')
    with p1.open() as f:
        prior = {(r['split'],r['seed'],r['id'],r['arm']):list(map(int,r['rotation_predictions'].split(',')))
                 for r in csv.DictReader(f,delimiter='\t') if r['arm'] in
                 ('Gemini-3.8-flash','GPT-4.1 (exact option)','Pure-Local','SFT-Single','SFT-Cyclic')}
    audit = load(root/'reports/paper_p4_scale_9b/audit.json')
    frozen = root.parent/'native-joint-evidence-v1/artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91'
    count = 0
    for key,stats in summary['results'].items():
        split,size,seed = key.split('/')
        rows = load(run/'scored'/key/'records.json')
        path = run/'blind'/size/seed/split/'rows.jsonl'
        goldpath = Path(__file__).resolve().parents[1]/'data/annotations/native_official_v3'
        gold = {r['id']:r for r in map(json.loads,(goldpath/(('val' if split=='dev' else 'test')+
                '_gold.jsonl')).read_bytes().splitlines())}
        other = {}
        if size=='9B':
            folder = Path(audit['run'])/'blind'/split
            f = folder/(seed+'.json')
            if digest(folder/'seal.json')!=audit['blind'][split] or digest(f)!=load(folder/'seal.json')[seed]:
                raise ValueError('9B historical predictions mismatch')
            other = {r['id']:r['predictions'] for r in load(f)}
        public = load(frozen/(split+'.json'))
        for rec,blind,it in zip(rows,map(json.loads,path.read_bytes().splitlines()),public,strict=True):
            if rec['uncached_sample_seconds']!=blind['uncached_sample_seconds']:
                raise ValueError('Timing probe mismatch')
            if it['id']!=rec['id'] or it['source_group']!=rec['source_group'] or not np.isclose(
                    rec['seconds'],blind['readout_seconds']+blind['observation_seconds'],atol=1e-12,rtol=0):
                raise ValueError('Source group, latency or item mismatch')
            for arm,pred in rec['arms'].items():
                if arm.startswith('FrameGuard-'):
                    continue
                expected = (other[rec['id']][arm] if other and arm.startswith('SFT-') else
                            prior[split,seed,rec['id'],arm])
                if pred!=expected:
                    raise ValueError('Historical reference mismatch')
            label = gold[rec['id']]
            if (rec['id']!=blind['id'] or rec['arms']['FrameGuard-Local-R2']!=blind['predictions']
                or rec['family']!=label['family'] or rec['y']!=ord(label['answer'])-65):
                raise ValueError('Unbound scored prediction')
        count += verify_stats(key,rows,stats)
    for key,stats in summary['three_seed_means'].items():
        rows = []
        for seed in ('20261125','20261126','20261127'):
            rows.extend(load(run/'scored'/key/seed/'records.json'))
        count += verify_stats(key,rows,stats)
    with (run/'independent_recount.json').open('x') as f:
        json.dump(dict(checked_cells=count,blind_sha256=digest(seal),metrics_sha256=digest(run/'metrics.json')),f)



def verify_stats(key,rows,stats):
    count = 0
    for family,entry in stats.items():
        sub = [r for r in rows if family=='all' or r['family']==family]
        if len(sub)!=entry['n']:
            raise ValueError(family)
        if not np.isclose(np.mean([r['seconds'] for r in sub]),entry['mean_observation_and_readout_s']):
            raise ValueError('Latency mismatch')
        probes = [r['uncached_sample_seconds'] for r in sub if r['uncached_sample_seconds'] is not None]
        if len(probes)!=entry['uncached_sample_n'] or (probes and not np.isclose(
                sum(probes)/len(probes),entry['uncached_sample_mean_s'])):
            raise ValueError('Timing sample mismatch')
        groups = sorted({r['source_group'] for r in sub})
        index = {name:i for i,name in enumerate(groups)}
        member = [index[r['source_group']] for r in sub]
        counts = np.bincount(member)
        draws = np.random.default_rng(20260920).multinomial(len(groups),
            [1/len(groups)]*len(groups),size=2000)
        denominator = np.sum(draws*counts,axis=1)
        for metric,arms in entry['scores'].items():
            def correct(r,a):
                p = r['arms'][a]
                return p[0]==r['y'] if metric=='Vanilla' else set(p)=={r['y']}
            for arm,values in arms.items():
                pairs = [(correct(r,arm),correct(r,'FrameGuard-Local-R2')) for r in sub]
                actual = (sum(a for a,b in pairs),pairs.count((False,True)),pairs.count((True,False)))
                if actual!=tuple(values[n] for n in ('hits','wrong_to_right','right_to_wrong')):
                    raise ValueError((key,family,metric,arm))
                if not np.allclose([actual[0]/len(sub),(actual[1]-actual[2])/len(sub)],
                                   [values['accuracy'],values['delta']],rtol=0,atol=1e-12):
                    raise ValueError('Accuracy or net gain mismatch')
                totals = np.zeros(len(groups))
                for group,(a,b) in zip(member,pairs,strict=True):
                    totals[group] += int(b)-int(a)
                interval = np.percentile(np.sum(draws*totals,axis=1)/denominator,[2.5,97.5])
                if not np.allclose(interval,values['delta_ci95'],rtol=0,atol=1e-12):
                    raise ValueError('Cluster bootstrap mismatch')
                count += 1
    return count


if __name__=='__main__':
    recount(Path(sys.argv[1]))
