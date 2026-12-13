"""Independently recount R2 hit and transition counts from sealed model predictions.

Usage: v2_r2_recount.py RUN. Verify the blind digest, item and gold axes and
the reported per-family counts before writing the independent receipt.
"""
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
    count = 0
    for key,stats in summary['results'].items():
        split,size,seed = key.split('/')
        rows = load(run/'scored'/key/'records.json')
        path = run/'blind'/size/seed/split/'rows.jsonl'
        goldpath = Path(__file__).resolve().parents[1]/'data/annotations/native_official_v3'
        gold = {r['id']:r for r in map(json.loads,(goldpath/(('val' if split=='dev' else 'test')+
                '_gold.jsonl')).read_bytes().splitlines())}
        for rec,blind in zip(rows,map(json.loads,path.read_bytes().splitlines()),strict=True):
            label = gold[rec['id']]
            if (rec['id']!=blind['id'] or rec['arms']['FrameGuard-Local-R2']!=blind['predictions']
                or rec['family']!=label['family'] or rec['y']!=ord(label['answer'])-65):
                raise ValueError('Unbound scored prediction')
        for family,entry in stats.items():
            sub = [r for r in rows if family=='all' or r['family']==family]
            if len(sub)!=entry['n']:
                raise ValueError(family)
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
                    totals = np.zeros(len(groups))
                    for group,(a,b) in zip(member,pairs,strict=True):
                        totals[group] += int(b)-int(a)
                    interval = np.percentile(np.sum(draws*totals,axis=1)/denominator,[2.5,97.5])
                    if not np.allclose(interval,values['delta_ci95'],rtol=0,atol=1e-12):
                        raise ValueError('Cluster bootstrap mismatch')
                    count += 1
    with (run/'independent_recount.json').open('x') as f:
        json.dump(dict(checked_cells=count,blind_sha256=digest(seal),metrics_sha256=digest(run/'metrics.json')),f)


if __name__=='__main__':
    recount(Path(sys.argv[1]))
