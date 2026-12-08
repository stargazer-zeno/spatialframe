"""Compare frozen working points to descriptive, exactly rate-matched controls.

Usage: REPORT. Interpolates between already frozen uncertainty thresholds and
replays 128 Bernoulli reference draws at each seed's realized call rate. These
comparisons are descriptive; the deployed thresholds and policies stay frozen.
"""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from paper_p1_evidence import read
from paper_p1_direct import save


def bracket(values,target):
    seq=sorted(values)
    for rate,name in seq:
        if abs(rate-target)<1e-12:return name,name,0.
    lo=max(pair for pair in seq if pair[0]<target)
    hi=min(pair for pair in seq if pair[0]>target)
    return lo[1],hi[1],(target-lo[0])/(hi[0]-lo[0])


def matches(out):
    m=read(out/'metrics.json');cfg=read(out/'protocol.json');cols=read(out/'columns.json')
    with gzip.open(out/'questions.jsonl.gz','rt') as f:records=[json.loads(l) for l in f]
    result={}
    for split,table in m.items():
        selected=[r for r in records if r['split']==split];summary={}
        n=len(selected)//3
        groups=[r['group'] for r in selected[:n]]
        uniq,idx=np.unique(groups,return_inverse=True)
        weights=np.random.default_rng(20260920).multinomial(len(uniq),np.ones(len(uniq))/len(uniq),size=2000)[:,idx]
        acts=np.unpackbits(np.array([np.frombuffer(bytes.fromhex(r['bits']),dtype=np.uint8) for r in selected]),axis=1)
        acts=acts[:,:len(cols)].reshape(3,n,-1)
        direct=np.array([r['skip'][0]==r['gold'] for r in selected]).reshape(3,n).astype(float)
        gain=np.array([int(r['call'][0]==r['gold'])-int(r['skip'][0]==r['gold']) for r in selected]).reshape(3,n)
        for label,pick in cfg['picks'].items():
            use=acts[:,:,cols.index(pick)]
            data=summary[label]={}
            rand=np.stack([(np.random.default_rng(20260920+s).random((128,n))<use[j].mean()).mean(axis=0)
                           for j,s in enumerate(cfg['seeds'])])
            alternatives={'Random-matched':rand}
            for arm in ('Entropy','Margin','CE-budget'):
                pool=[(t['call_rate'],name) for name,t in table.items() if name.startswith(arm+':')]
                l,h,w=bracket(pool,table[pick]['call_rate'])
                alternatives[arm]=(1-w)*acts[:,:,cols.index(l)]+w*acts[:,:,cols.index(h)]
                target=table[pick]['vanilla']['mean']
                # Minimum achievable calls at that accuracy on line segments of the frozen threshold sweep.
                rates=[]
                ordered=sorted(pool)
                for (a,na),(b,nb) in zip(ordered,ordered[1:]):
                    x,y=[table[k]['vanilla']['mean'] for k in (na,nb)]
                    if x>=target:rates.append(a)
                    if y>=target:rates.append(b)
                    if (x-target)*(y-target)<0:rates.append(a+(b-a)*(target-x)/(y-x))
                data[arm]=dict(frozen_neighbor_points=[l,h],mixture_weight=w,
                    equal_accuracy_rate=min(rates) if rates else None)
            for arm,ref in alternatives.items():
                d=(use-ref)*gain
                boot=weights@d.mean(axis=0)/weights.sum(axis=1)
                dst=data.setdefault(arm,{})
                dst.update(reference_calls=float(ref.mean()),reference_accuracy=float((direct+ref*gain).mean()),
                    reference_correct=(direct+ref*gain).sum(axis=1).tolist(),delta=float(d.mean()),
                    fixed=np.maximum(d,0).sum(axis=1).tolist(),harmed=np.maximum(-d,0).sum(axis=1).tolist(),
                    ci95=np.quantile(boot,[.025,.975]).tolist())
        result[split]=summary
    save(out/'rate_matches.json',result)


if __name__=='__main__':matches(Path(sys.argv[1]))
