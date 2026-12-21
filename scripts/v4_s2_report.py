"""Verify S2 probe decisions and join development labels only for scoring.

Usage: AV2_RUN RUN NEW_REPORT_DIR. Summarize full-denominator source-paired
differences, actions, new measurements, and historical frozen controls.
"""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

from v4_av2_frames import lines
from v4_av2_verify import locate
from v4_s1_packet import read,save
from v4_s1_verify import require,filehash
from v4_s2_replay import ACTIONS,BUDGET,SEEDS,decide,hypotheses
from v4_s2_av import QUOTA
from v3_s4_evaluate import ASSETS,PINS


def paired(a,b,groups):
    diff=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    _,index=np.unique(groups,return_inverse=True)
    totals=np.bincount(index,weights=diff)
    sizes=np.bincount(index)
    rng=np.random.default_rng(20261227)
    draws=rng.integers(len(totals),size=(5000,len(totals)))
    bootstrap=totals[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    return dict(n=len(a),groups=len(sizes),delta=float(diff.mean()),
                gain=int(sum(diff>0)),harm=int(sum(diff<0)),
                ci=np.quantile(bootstrap,[.025,.975]).tolist())


def auc(score,hits):
    score=np.asarray(score)
    d=score[hits,None]-score[~hits][None,:]
    return float(((d>0)+.5*(d==0)).mean())


def av_score(av,run):
    result=read(run/'av_decisions.json')
    require(len(result)==240 and len({r['id'] for r in result})==240,'AV2 denominator')
    seal=read(Path('reports/v4_av2_pilot/manifest.json'))
    for key in ['dev.private.json','dev.sources.json']:
        require(filehash(av/'cohort'/key)==seal['files'][key],'S1 split changed')
    require(filehash(av/'site_clusters.json')==read(Path('reports/v4_av2_pilot/audit.json'))['source']['sites_sha256'],
            'clusters changed')
    sites=read(av/'site_clusters.json')['memberships']['dev']
    truth=read(av/'cohort/dev.private.json')
    src=read(av/'cohort/dev.sources.json')
    dev_keys={v['key'] for v in src.values()}
    require(filehash(av/'frames.json')==seal['inputs']['frames.json'],'source changed')
    records={f['key']:f['aligned'] for f in read(av/'frames.json') if f['key'] in dev_keys}
    labels=np.array([t['answer'] for t in truth])
    groups=[sites[t['group']] for t in truth]
    mask=np.array([t['body'] for t in truth])
    metrics={}
    scores={}
    pairs={}
    for m in result[0]['decisions']:
        decisions=[r['decisions'][m] for r in result]
        hits=np.array([p['y']==label for p,label in zip(decisions,labels)])
        scores[m]=hits
        both={}
        counts=Counter()
        matched=0
        for i,(t,r,d) in enumerate(zip(truth,result,decisions,strict=True)):
            require(t['id']==r['id'] and t['group']==r['sha'],'question order')
            steps=d['steps']
            require(len(steps)==len(set(steps))<=2 and not {'viewer','mirror'}<=set(steps),'stale view')
            require(t['body'] or not steps,'bill for screen')
            counts.update(steps)
            if t['kind'] in ('base','frame'):
                both.setdefault(t['group'],[]).append(hits[i])
            if t['body']:
                s=src[t['group']]
                boxes=records[s['key']]['boxes']
                matched+=int(all(d['match'][k] is not None and locate(d['match'][k],boxes,s['names'].index(k))
                                 for k in [t['viewer'],t['target']]))
        require(len(both)==60 and all(len(v)==2 for v in both.values()),'incomplete frame contrast')
        pairs[m]=[all(v) for v in both.values()]
        if m in ('info','margin','risk','random'):
            require(all(counts[k]==QUOTA for k in ('target','viewer','mirror')),'AV2 quota')
        metrics[m]=dict(correct=int(hits.sum()),driver=int(hits[mask].sum()),screen=int(hits[~mask].sum()),
                        matched_driver=matched,paired=sum(pairs[m]),det=sum(d['det'] for d in decisions),
                        oa=sum(d['oa'] for d in decisions),seconds=sum(d['sec'] for d in decisions),steps=dict(counts))
    require(metrics['none']['correct']==230 and metrics['none']['paired']==55,'S1 anchor')
    for m in scores:
        metrics[m]['vs_none']=paired(scores[m],scores['none'],groups)
    return dict(n=len(result),driver_n=int(mask.sum()),metrics=metrics,
        info_vs_margin=paired(scores['info'],scores['margin'],groups),
        pair_info_vs_margin=paired(pairs['info'],pairs['margin'],[sites[k] for k in both]),evidence_verified=False)


def history(keys,labels):
    seal=read(Path('reports/v4_s0_diagnostics/audit.json'))
    def checked(name):
        path=Path(seal['run'])/name
        require(filehash(path)==seal['sha256'][name],name)
        return path
    with np.load(checked('replay/axes.npz')) as z:
        pos={k:i for i,k in enumerate(z['ids'].tolist())}
        ix=[pos[k+'-clean'] for k in keys]
    out={}
    for model in ['Qwen2.5-VL-7B-Instruct','Qwen3.5-4B']:
        with np.load(checked('replay/'+model+'.npz')) as z:
            out[model]={}
            for m in ('Direct-Cyclic','S2-Dual-Stream','SymGuard-RL-Balanced','Probe-Allo','UP-SymPL-Geo'):
                a=z[m][:,ix,:]
                out[model][m]=dict(hits=(a[:,:,0]==labels).sum(1).tolist(),
                                   accuracy=float((a[:,:,0]==labels).mean()),
                                   historical_cost=float(a[:,:,3].mean()/100))
    return out


def score3(run):
    records=read(run/'decisions.json')
    queries=read(run/'queries.json')
    views=lines(run/'views.jsonl')
    seal=read(run/'views_seal.json')
    require(seal['inputs']==filehash(run/'queries.json') and seal['observations']==filehash(run/'views.jsonl'),
            'unsealed views')
    schedule={**read(run/'schedule.json'),**read(run/'conditional.json')}
    ids=[q['id'] for q in queries]
    require(len(ids)==len(set(ids))==915,'3DSR denominator')
    for i,(q,r,v) in enumerate(zip(queries,records,views,strict=True)):
        require(q['id']==r['id']==v['id'] and r['states']<=8,'misaligned decision')
        p=hypotheses(q['pairs'],q['objects'],q['relation'])
        for m,d in r['rules'].items():
            expected=[a for a,ix in schedule[m].items() if i in ix]
            require(sorted(d['actions'])==sorted(expected),'unbilled probe')
            y,prob=decide(q,p,d['actions'],v)
            require((y,prob)==(d['y'],d['p']),'inconsistent decision')
    pin=Path('reports/v3_s0_readiness/seal.json')
    require(filehash(pin)==PINS['v3_s0_readiness/seal.json'],'3DSR manifest')
    names=['public_inputs/3DSRBench.jsonl','sealed_gold/3DSRBench.jsonl']
    for name in names:
        require(filehash(ASSETS/name)==read(pin)['manifests'][name],name)
    pub,gold=[{x['id']:x for x in lines(ASSETS/name)} for name in names]
    for q in queries:
        a=pub[q['id']]
        require(q['group']==a['source_group'] and q['sha']==a['image_sha256'] and
                q['query']==dict(question=a['question'],options=a['options']),'row drift')
    labels=np.array([gold[k]['answer_index'] for k in ids])
    groups=[q['group'] for q in queries]
    lr=np.array([q['relation']=='REL_LR' for q in queries])
    multi=np.array([len(q['pairs'])>1 for q in queries])
    valid=np.array([bool(q['pairs']) for q in queries])
    require((lr.sum(),multi.sum(),valid.sum())==(467,639,901),'geometry count')
    hits={}
    metrics={}
    for m in list(records[0]['base'])+list(records[0]['rules']):
        rule=m in records[0]['rules']
        actions=[r['rules'][m]['actions'] if rule else
                 (['joint'] if m=='replace_pair' and multi[i] else
                 ['mirror'] if m in ('average_pose','replace_pose') and valid[i] else [])
                 for i,r in enumerate(records)]
        y=np.array([r['rules'][m]['y'] if rule else r['base'][m] for r in records])
        require(np.all(y[~valid]==-1) and np.isin(y[valid],[0,1]).all(),'missing predictions')
        counts={a:sum(a in acts for acts in actions) for a in ACTIONS}
        if m in ('info','margin','after_joint','after_mirror',*[str(s) for s in SEEDS]):
            require(all(n==BUDGET for n in counts.values()),'matched counts')
        sec=sum((v['det_sec'] if 'joint' in a else 0.)+(v['oa_sec'] if 'mirror' in a else 0.)
                for a,v in zip(actions,views))
        hit=y==labels
        hits[m]=hit
        metrics[m]=dict(correct=int(hit.sum()),lr=int(hit[lr].sum()),front=int(hit[~lr].sum()),
                        multi=int(hit[multi].sum()),cost=counts,seconds=sec,
                        twice=sum(len(a)==2 for a in actions))
        if rule:
            prob=np.array([r['rules'][m]['p'] for r in records if r['states']])
            metrics[m]['brier_available']=float(np.mean((prob-labels[valid])**2))
    require([metrics[k]['correct'] for k in ['first','vote3','vote8','weighted8']]==[692,690,681,684],
            'old candidate scores')
    for m,h in hits.items():
        metrics[m]['vs_first']=paired(h,hits['first'],groups)
    contrast={}
    for a,b in [('info','margin'),('info','none'),('info','info_mirror'),('info','info_joint'),
                ('all','best_one'),('all','mirror'),('all','joint'),('after_joint','info'),
                ('after_mirror','info'),('info','first')]:
        contrast[a+'__'+b]=paired(hits[a],hits[b],groups)
    signals=dict(raw=[r['raw'] for r in records if r['states']>2],
                 agreement=[np.mean([a[2]==q['pairs'][0][2] for a in q['pairs']]) for q in queries if len(q['pairs'])>1],
                 prior=[abs(r['rules']['none']['p']-.5) for r in records if r['states']>2],
                 neg_gain=[-max(r['gain'].values()) for r in records if r['states']>2])
    interventions={}
    for key in ACTIONS:
        moved=hits[key]!=hits['none']
        interventions[key]=dict(corrected=int(sum(moved&hits[key])),broken=int(sum(moved&~hits[key])),
             changed=int(sum(moved)),conditional_swaps=len(set(schedule['info'][key])-
             set(schedule['after_'+('joint' if key=='mirror' else 'mirror')][key])))
    by_group={}
    for name,mask in [('multiple',multi),('singleton',valid&~multi),('left_right',lr),('front_back',~lr)]:
        by_group[name]=paired(hits['info'][mask],hits['margin'][mask],np.asarray(groups)[mask])
    return dict(n=915,missing=14,groups=len(set(groups)),multi=639,metrics=metrics,comparisons=contrast,
                per_action_vs_none=interventions,info_vs_margin_by_slice=by_group,
                first_correct_auc_multi={k:auc(v,hits['first'][multi]) for k,v in signals.items()},
                historical=history(ids,labels),evidence_verified=False)


def report(av,run,dest):
    av2=av_score(av,run)
    natural=score3(run)
    dest.mkdir(parents=True)
    save(dest/'av2.json',av2)
    save(dest/'3dsr.json',natural)
    (dest/'design.md').write_bytes((run/'design.md').read_bytes())
    code=[*sorted(Path('scripts').glob('v4_s2_*.py')),Path('src/mirrorframe/verification_v4.py')]
    files=['queries.json','probe_manifest.json','av_schedule.json','av_decisions.json','views_seal.json',
           'views.jsonl','schedule.json','conditional.json','decisions.json']
    save(dest/'audit.json',dict(run=run.name,av=av.name,code={str(p):filehash(p) for p in code},
         artifacts={k:filehash(run/k) for k in files},files={p.name:filehash(p) for p in dest.iterdir()},
         python=sys.version.split()[0],numpy=np.__version__,evidence_verified=False))
    print('audited',natural['n'],av2['n'],filehash(dest/'audit.json'))


if __name__=='__main__':
    report(*map(Path,sys.argv[1:]))
