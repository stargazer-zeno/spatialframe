"""Compare the fixed-camera area-matched replication to MQ17's main run.

Usage: python -B scripts/mq17_area_score.py RUN MQ9 PRIMARY NEW.json.
Spell out repeated contexts, changes in original answers, and paired effects.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, checked
from mq16_fit import load, REVISIONS
from mq17_data import check
from mq17_stats import views
from mq17_score import join_views, archive


def margins(keys,scores):
    check(len(keys)==760 and np.isfinite(scores).all() and scores.shape==(760,6),
          'bad fixed set')
    out=[{} for _ in range(76)]
    for k in range(0,len(keys),2):
        i,name,j=keys[k]
        check(184<=i<260 and j==0 and keys[k+1]==[i,name,1] and name not in out[i-184],
              'bad key')
        z=scores[k:k+2]
        out[i-184][name]=np.logaddexp(z[:,4],z[:,5])-np.logaddexp(z[:,2],z[:,3])
    return out


def compare(old,new):
    def delta(names):
        a,b=(np.vstack([v[name] for v in rows for name in names]) for rows in (old,new))
        return dict(n=int(a.size),changed=int((np.sign(a)!=np.sign(b)).sum()),
                    maximum_abs=float(np.max(np.abs(a-b))),mean_abs=float(np.abs(a-b).mean()))
    return dict(original=delta(['original']),actual=delta(['hand0','hand1']),
                updated=delta(['hand_ref0','hand_ref1']))


def analyze(run,v,primary):
    doc=load(primary)
    rows=checked(run/'plan','items.jsonl','seal.json')
    check(load(run/'plan/seal.json')==doc['plan'],'plan changed')
    sources={}
    for model in REVISIONS:
        data=run/('area-'+model)
        seal=load(data/'seal.json')
        check(set(seal['files'])=={'config.json','outputs.jsonl'} and seal['n']==760 and
              seal['files']['config.json']==digest(data/'config.json'),'wrong seal')
        cfg=load(data/'config.json')
        main=doc['models'][model]
        keys,z,_,env=archive(run,model,rows)
        check(env==main['archive'],'wrong environment')
        check(all(cfg[k]==env['config'][k] for k in ('seed','model','revision','dtype',
            'attention','torch','transformers','jobs','pixels','labels','ids')) and cfg['batch']==10
            and cfg['code']==digest(Path(__file__).with_name('mq17_area.py')), 'condition mismatch')
        fixed=[i for i,key in enumerate(keys) if 184<=key[0]<260]
        ordered=[keys[i] for i in fixed]
        results=checked(data,'outputs.jsonl','seal.json')
        check([r['key'] for r in results]==ordered, 'order drift')
        old=margins(ordered,z[fixed])
        new=margins(ordered,np.array([r['scores'] for r in results]))
        sources[model]=old,new,seal,cfg['code']
    meta=join_views(v,'fixed',rows[184:260])
    out={}
    for model,(old,new,seal,code) in sources.items():
        check(views(old,meta,True)==doc['models'][model]['fixed'],'inconsistent main')
        out[model]=dict(repeated=compare(old,new),corrected=views(new,meta,True),
                        archive=seal,code=code)
    return dict(models=out,code=digest(Path(__file__)),source=digest(primary))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','mq9','primary','out'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    result=analyze(args.run,args.mq9,args.primary)
    dump(args.out,result)
    print(args.out)
    for name,values in result['models'].items():
        print(name,values['repeated'],values['corrected']['effects']['signed'])
