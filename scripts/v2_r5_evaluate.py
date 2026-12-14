"""Grade the sealed R5 prediction bank. Usage: v2_r5_evaluate.py RUN.

Verifies every expected blind file before opening the two frozen benchmarks.
Writes source-cluster intervals, seed counts and paired transitions to metrics.json.
"""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from v2_r5_collect_and_forward import (PRE,PRE_SHA,ROOT,REPORT,SIZES,SEEDS,digest,index,load,
    methods,require,semantic,upstream,verified,write)


def datasets(rows):
    public = index(rows)
    tables = defaultdict(list)
    refs = ROOT/'reports/v2_r0_readiness'
    hashes = upstream('v2_r0_readiness')
    labels = {}
    def add(field,group,unit):
        tables['CrossConsensus/'+field].append((group,unit))
        if all(public[k]['covered'] for k,_ in unit):
            tables['CrossConsensus-covered/'+field].append((group,unit))
    for field in ('body','screen','pairs'):
        name = 'p5_cross_consensus_'+field+'.json'
        for r in load(refs/name,hashes[name])['records']:
            require(r['evidence_verified'] is False and r['human_review'] is None,'label provenance')
            if field=='pairs':
                unit = [(r[k],labels[r[k]]) for k in ('body_id','screen_id')]
                require(all(public[k]['image_sha256']==r['image_sha256'] for k,_ in unit),'pair image')
                add(r['relation'],r['source_group'],unit)
            else:
                k = r['id']
                require(public[k]['frame']==field and public[k]['image_sha256']==r['image_sha256']
                        and list(map(semantic,public[k]['options']))==list(map(semantic,r['options'])),'label axis')
                labels[k] = list(map(semantic,r['options'])).index(semantic(r['answer']))
                unit = [(k,labels[k])]
            add(field,r['source_group'],unit)
    audit = load(PRE/'audit.json',PRE_SHA)
    groups = {r['key']:r['proposed_cluster'] for r in load(PRE/'metadata_group_proposal.json',audit['proposal_sha256'])}
    for r in load(ROOT/'reports/paper_p5_gemini_only/pairs.json',audit['source_pairs']):
        unit = []
        group = groups[r['pair_id']]
        for f in ('body','screen'):
            k = r[f]['id']
            require(public[k]['covered'] and public[k]['frame']==f,'P5-312 member')
            member = (k,'ABCD'.index(r[f]['choice']))
            tables['P5-312/'+f].append((group,[member]))
            unit.append(member)
        require(public[unit[0][0]]['image_sha256']==public[unit[1][0]]['image_sha256'],'P5-312 pair')
        tables['P5-312/pairs'].append((group,unit))
    for prefix,counts in [('CrossConsensus',(174,283,121)),('CrossConsensus-covered',(143,228,101)),('P5-312',(312,312,312))]:
        for f,n in zip(('body','screen','pairs'),counts):
            units = tables[prefix+'/'+f]
            require(len(units)==len({tuple(k for k,_ in u) for _,u in units})==n,'benchmark denominator')
    require([len(tables['CrossConsensus/'+k]) for k in ('same','opposite')]==[73,48],'relation axis')
    return tables


def contrasts(names):
    pairs = [(a,'SFT-Cyclic') for a in names if a!='SFT-Cyclic']
    for track,hard in [('Local','FrameGuard-Local-R2'),('Hybrid','Hybrid FrameGuard-R1')]:
        for point in ('High','Balanced'):
            a = track+' RL-'+point
            if a in names:
                peers = [hard,track+' R3-Pooled-Cyclic',track+' CE-'+point,track+' CE-Budget-Aligned',
                         'Gemini-3.8-Flash Direct','Hybrid R-Marked']
                if track=='Hybrid':
                    peers.append('Local RL-'+point)
                pairs.extend((a,b) for b in peers if b in names)
    for cloud in ('Gemini-3.8-Flash Direct','Hybrid R-Marked','Hybrid FrameGuard-R1','Hybrid RL-High','Hybrid RL-Balanced'):
        if cloud in names:
            pairs.extend((a,cloud) for a in names if not a.startswith(('Hybrid ','Gemini-')))
    return list(dict.fromkeys(pairs))


def statistics(units,banks,names):
    groups,ix = np.unique([g for g,_ in units],return_inverse=True)
    count = len(groups)
    weights = np.random.default_rng(20260920).multinomial(count,[1/count]*count,2000)
    denominators = weights @ np.bincount(ix)
    def interval(a):
        total = np.bincount(ix,weights=a.sum(axis=0))
        return np.percentile((weights @ total)*100/(len(banks)*denominators),[2.5,97.5]).round(9).tolist()
    result = dict(n=len(units),source_groups=count,calls={})
    for mode in ('Vanilla','Circular'):
        scores = {}
        section = result[mode] = dict(arms={},paired={})
        for arm in names:
            hits = []
            calls = []
            for bank in banks:
                hits.append([all(all(x==y for x in (bank[k]['predictions'][arm][:1] if mode=='Vanilla'
                    else bank[k]['predictions'][arm])) for k,y in unit) for _,unit in units])
                calls.append(sum(bank[k]['calls'][arm] for _,unit in units for k,_ in unit))
            a = scores[arm] = np.array(hits,int)
            section['arms'][arm] = dict(hits=a.sum(1).tolist(),accuracy=float(a.mean()),ci95_pct=interval(a))
            q = sum(len(u) for _,u in units)
            result['calls'][arm] = dict(counts=calls,questions_per_seed=q,rate=sum(calls)/(len(banks)*q))
        for a,b in contrasts(names):
            d = scores[a]-scores[b]
            section['paired'][a+' minus '+b] = dict(fixed=(d==1).sum(1).tolist(),harmed=(d==-1).sum(1).tolist(),
                                                     delta_pp=float(100*d.mean()),ci95_pp=interval(d))
    return result


def evaluate(run):
    rows,banks = verified(run)
    out = {}
    for name,units in datasets(rows).items():
        out[name] = {size:statistics(units,banks[size],methods(size,not name.startswith('CrossConsensus/')))
                     for size in SIZES}
    REPORT.mkdir(exist_ok=True)
    write(REPORT/'metrics.json',dict(seal=digest(run/'blind/seal.json'),seeds=SEEDS,bootstrap_seed=20260920,
          draws=2000,evidence_verified=False,human_review=None,tables=out))
    write(REPORT/'seal.json',load(run/'blind/seal.json'))


if __name__=='__main__':
    evaluate(Path(sys.argv[1]))
