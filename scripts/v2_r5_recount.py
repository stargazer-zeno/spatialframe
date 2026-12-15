"""Independently count R5 hits, paired flips, calls and bootstrap intervals.

Usage: v2_r5_recount.py RUN. Verify blind inputs before loading references,
then verify each reported statistic and publish the receipt and Markdown tables.
"""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from v2_r5_collect_and_forward import PRE,PRE_SHA,REPORT,ROOT,SIZES,upstream,digest,load,methods,require,verified,write
from v2_r5_evaluate import contrasts


def recount_section(units,banks,names,section):
    group_names = sorted({g for g,_ in units})
    require((section['n'],section['source_groups'])==(len(units),len(group_names)),'recount denominator')
    weights = np.random.default_rng(20260920).multinomial(len(group_names),
        [1/len(group_names)]*len(group_names),size=2000)
    sizes = [sum(g==name for g,_ in units) for name in group_names]
    denom = weights.dot(sizes)*len(banks)
    def verify_ci(values,expected):
        totals = defaultdict(int)
        for row in values:
            for (g,_),value in zip(units,row,strict=True):
                totals[g] += int(value)
        samples = weights.dot([totals[g] for g in group_names])*100/denom
        np.testing.assert_allclose(np.quantile(samples,[.025,.975]),expected,rtol=0,atol=1e-8)
    for mode in ('Vanilla','Circular'):
        ref = section[mode]
        require(set(ref['arms'])==set(section['calls'])==set(names),'method set')
        scores = {}
        for arm in names:
            hits,calls = [],[]
            for bank in banks:
                values,used = [],0
                for _,unit in units:
                    valid = True
                    for k,y in unit:
                        vector = bank[k]['predictions'][arm]
                        valid &= (vector[0]==y if mode=='Vanilla' else set(vector)=={y})
                        used += int(bank[k]['calls'][arm])
                    values.append(int(valid))
                hits.append(values)
                calls.append(used)
            scores[arm] = hits
            stat = ref['arms'][arm]
            counts = list(map(sum,hits))
            q = sum(len(u) for _,u in units)
            require(section['calls'][arm]==dict(counts=calls,questions_per_seed=q,rate=sum(calls)/(len(banks)*q))
                    and stat['hits']==counts and stat['accuracy']==sum(counts)/(len(banks)*len(units)),'hit/call mismatch')
            verify_ci(hits,stat['ci95_pct'])
        require(set(ref['paired'])=={a+' minus '+b for a,b in contrasts(names)},'paired contrasts')
        for pair,stat in ref['paired'].items():
            a,b = pair.split(' minus ')
            diff = [[x-y for x,y in zip(left,right,strict=True)] for left,right in zip(scores[a],scores[b],strict=True)]
            require([d.count(1) for d in diff]==stat['fixed'] and [d.count(-1) for d in diff]==stat['harmed']
                    and abs(100*sum(map(sum,diff))/(len(units)*len(banks))-stat['delta_pp'])<1e-10,'paired flips')
            verify_ci(diff,stat['ci95_pp'])


def reference_units(rows):
    """Rebuild frame and pair memberships independently of the grader joins."""
    covered = {r['id'] for r in rows if r['covered']}
    hashes = upstream('v2_r0_readiness')
    out = defaultdict(list)
    by_id = {}
    for frame in ('body','screen','pairs'):
        name = 'p5_cross_consensus_'+frame+'.json'
        records = load(ROOT/'reports/v2_r0_readiness'/name,hashes[name])['records']
        for row in records:
            fields = [frame]
            if frame=='pairs':
                keys = [row['body_id'],row['screen_id']]
                fields.append('same' if row['body_answer'].split()[0]==row['screen_answer'] else 'opposite')
            else:
                keys = [row['id']]
                selected, = [i for i,o in enumerate(row['options']) if o.lower().strip()==row['answer']]
                by_id[keys[0]] = selected
            unit = (row['source_group'],[(k,by_id[k]) for k in keys])
            for field in fields:
                out['CrossConsensus/'+field].append(unit)
                if covered.issuperset(keys):
                    out['CrossConsensus-covered/'+field].append(unit)
    audit = load(PRE/'audit.json',PRE_SHA)
    clusters = {x['key']:x['proposed_cluster'] for x in load(PRE/'metadata_group_proposal.json',audit['proposal_sha256'])}
    for row in load(ROOT/'reports/paper_p5_gemini_only/pairs.json',audit['source_pairs']):
        group = clusters[row['pair_id']]
        members = [(row[f]['id'],ord(row[f]['choice'])-65) for f in ('body','screen')]
        out['P5-312/pairs'].append((group,members))
        out['P5-312/body'].append((group,members[:1]))
        out['P5-312/screen'].append((group,members[1:]))
    return out


def recount(run):
    rows,banks = verified(run)
    metrics = load(REPORT/'metrics.json')
    require(metrics['seal']==digest(run/'blind/seal.json')==digest(REPORT/'seal.json'),'blind identity')
    tables = reference_units(rows)
    require(set(tables)==set(metrics['tables']),'table coverage')
    lines = ['# R5 双规模盲测终评','','用途：按封存题目查阅三种子命中及调用率。来源簇配对翻转及区间见 metrics.json。',
             '', '标签为机器共识，evidence_verified=false，human_review=null。调用率以题为单位。']
    for cohort, title in [('CrossConsensus','P5-CrossConsensus 全分母'),
                          ('CrossConsensus-covered','CrossConsensus-covered 云端同题对照'),
                          ('P5-312','P5-312 全集')]:
        sections = [metrics['tables'][cohort+'/'+axis]['4B'] for axis in ('body','screen','pairs')]
        counts = [section['n'] for section in sections]
        lines.extend(['', f'## {title} · 4B Circular', '',
                      f'| 方法 | Body（{counts[0]}） | Screen（{counts[1]}） | 双题全对（{counts[2]}） |',
                      '|---|---:|---:|---:|'])
        for arm in sections[0]['Circular']['arms']:
            values = [section['Circular']['arms'][arm]['accuracy'] for section in sections]
            lines.append('| '+arm+' | '+' | '.join(f'{v:.2%}' for v in values)+' |')
        lines.append('')
        for comp in ('Local RL-High minus FrameGuard-Local-R2','Local RL-High minus Local CE-High'):
            diff = sections[2]['Circular']['paired'][comp]
            lo, hi = diff['ci95_pp']
            meaning = '区间包含零，差异方向未定' if lo <= 0 <= hi else ('区间全正' if lo > 0 else '区间全负')
            lines.append(f"- 双题全对率 {comp} 为 {diff['delta_pp']:+.2f} pp "
                         f"[{lo:+.2f}, {hi:+.2f}]（来源簇配对 95% CI，{meaning}）。")
    for name,units in tables.items():
        for size in SIZES:
            section = metrics['tables'][name][size]
            names = methods(size,not name.startswith('CrossConsensus/'))
            recount_section(units,banks[size],names,section)
            lines.extend(['',f'## {name} · {size} · n={len(units)}','',
                          '| 方法 | Vanilla 命中 | 95% CI (%) | Circular 命中 | 95% CI (%) | 调用率 |',
                          '|---|---|---|---|---|---|'])
            for arm in names:
                v,c = (section[m]['arms'][arm] for m in ('Vanilla','Circular'))
                lines.append(f"| {arm} | {v['hits']} | {v['ci95_pct']} | {c['hits']} | {c['ci95_pct']} | {section['calls'][arm]['rate']:.2%} |")
    write(REPORT/'independent_recount.json',dict(tables=len(tables)*len(SIZES),blind_sha256=metrics['seal'],
          metrics_sha256=digest(REPORT/'metrics.json'),verified=True))
    (REPORT/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    recount(Path(sys.argv[1]))
