"""Score fully sealed P1 outputs and independently rebuild per-item tables and metrics.

Usage: paper_p1_metrics.py RUN OUTPUT. Verify receipts before opening gold.
Source groups are sampled in pairs for all arms/seeds, 2000 draws with seed 20260920.
"""
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from native_chain_scores import SEEDS
from paper_p1_direct import INPUT,digest,save
from paper_p1_evidence import read

CORE=('Base','SFT-Single','SFT-Cyclic','RO','R-Marked','Init','Always-Call')
EXTERNAL={'api':'Gemini-3.8-flash','9B':'Qwen3.5-9B','gpt-4.1':'GPT-4.1'}
GOLD=Path('data/annotations/native_official_v3')


def verify(root, files):
    for name,expected in files.items(): assert digest(root/name)==expected, name


def check_seals(run):
    seals={}
    for b in ['4B',*EXTERNAL]:
        path=run/b/'seal.json'; files=read(path)['files'];assert len(files)==1663
        verify(run,files);seals[str(path.relative_to(run))]=digest(path)
    for seed in SEEDS:
        path=run/'ablations'/str(seed)/'seal.json'
        assert set(read(path))=={'dev','test'}
        verify(path.parent,{k+'.json':v for k,v in read(path).items()})
        seals[str(path.relative_to(run))]=digest(path)
        path=run/'local_point_format'/str(seed)/'seal.json'
        assert digest(path.parent/'dev.json')==read(path)['dev']
        seals[str(path.relative_to(run))]=digest(path)
        path=run/'pure_local'/str(seed)/'seal.json'
        assert len(read(path))==556;verify(path.parent/'rows',read(path))
        seals[str(path.relative_to(run))]=digest(path)
    save(run/'seal.json',seals)


def exact_option_slot(receipt, options):
    """Accept a valid bare letter or the exact labeled text displayed at its slot."""
    if receipt['slot'] in range(len(options)): return receipt['slot']
    normalize=lambda text: ' '.join(text.casefold().strip().split()).rstrip('.。')
    response=normalize(receipt['text'])
    for slot,original in enumerate(receipt['order']):
        displayed='ABCD'[slot]+options[original][1:]
        if response==normalize(displayed): return slot
    return -1


def join(run,split):
    items=read(INPUT/(split+'.json'))
    gold={r['id']:r for r in (json.loads(s) for s in (GOLD/(('val' if split=='dev' else 'test')+'_gold.jsonl')).read_text().splitlines())}
    assert len(items)==len(gold)==len({r['id'] for r in items}) and set(gold)=={r['id'] for r in items}
    rows=[]
    for seed in SEEDS:
        a=read(run/'ablations'/str(seed)/(split+'.json'))
        sensitivity={r['id']:r for r in read(run/'local_point_format'/str(seed)/'dev.json')} if split=='dev' else {}
        for item,v in zip(items,a,strict=True):
            k=item['id'];assert v['id']==k;g=gold[k]; n=len(item['options']);y=ord(g['answer'])-65
            assert g['n']==n and y in range(n)
            preds=v['predictions'].copy()
            local=None
            if split=='dev':
                local=read(run/'pure_local'/str(seed)/'rows'/(k+'.json'))
                preds['Pure-Local']=local['predictions']
                preds['Pure-Local (point format)']=sensitivity[k]['predictions']
            external={}
            for b,arm in EXTERNAL.items():
                receipt=read(run/b/split/(k+'.json')); results=receipt['results']
                assert len(results)==n and all(x['shift']==j and x['order']==[(j+i)%n for i in range(n)] for j,x in enumerate(results))
                preds[arm]=[x['order'][x['slot']] if x['slot'] in range(n) else -1 for x in results]
                external[arm]=receipt
                if b in ('api','gpt-4.1'):
                    alternate=arm+' (exact option)'
                    slots=[exact_option_slot(x,item['options']) for x in results]
                    preds[alternate]=[x['order'][v] if v>=0 else -1 for x,v in zip(results,slots,strict=True)]
                    external[alternate]=receipt
            for arm,values in preds.items():
                assert len(values)==n
                usage=[r.get('usage') or {} for r in external.get(arm,{}).get('results',[])]
                rows.append(dict(split=split,id=k,source_group=item['source_group'],family=g['family'],seed=seed,
                    arm=arm,correct_option=y,original_prediction=values[0],rotation_predictions=','.join(map(str,values)),
                    vanilla=int(values[0]==y),circular=int(all(v==y for v in values)),
                    invalid=sum(v<0 for v in values),original_invalid=int(values[0]<0),
                    calls=int(arm=='Always-Call' or (arm in ('RO','R-Marked','Init','Pure-Local','Pure-Local (point format)') and v['request'])),
                    receipt_seconds=external.get(arm,{}).get('seconds'),local_observation_s=local['observation_seconds'] if arm=='Pure-Local' else None,
                    local_readout_s=local['readout_seconds'] if arm=='Pure-Local' else None,
                    api_prompt_tokens=sum(x.get('prompt_tokens',0) for x in usage),
                    api_completion_tokens=sum(x.get('completion_tokens',0) for x in usage),
                    api_refusals=sum(bool(r.get('refusal')) or r.get('finish') in ('content_filter','safety','SAFETY') for r in external.get(arm,{}).get('results',[]))))
    return rows


def summarize(rows):
    arms=list(dict.fromkeys(r['arm'] for r in rows));family=np.array([r['family'] for r in rows if r['arm']=='Init' and r['seed']==SEEDS[0]])
    keys=[r['id'] for r in rows if r['arm']=='Init' and r['seed']==SEEDS[0]]
    groups=[r['source_group'] for r in rows if r['arm']=='Init' and r['seed']==SEEDS[0]]
    uniq,idx=np.unique(groups,return_inverse=True);size=np.bincount(idx)
    rng=np.random.default_rng(20260920);weights=rng.multinomial(len(uniq),np.full(len(uniq),1/len(uniq)),size=2000)
    den=weights@size
    def metric(v):
        vec=v.mean(axis=0)
        sample=weights@np.bincount(idx,weights=vec)/den
        return dict(mean=float(vec.mean()),ci95=np.quantile(sample,[.025,.975]).tolist(),per_seed=v.mean(axis=1).tolist(),
                    per_seed_counts=v.sum(axis=1).tolist())
    data={};cost={}
    for arm in arms:
        subsets=[[r for r in rows if r['arm']==arm and r['seed']==s] for s in SEEDS]
        assert all([r['id'] for r in sub]==keys for sub in subsets)
        data[arm]={k:np.array([[r[k] for r in sub] for sub in subsets]) for k in ['vanilla','circular','calls']}
        sub=subsets[0]
        cost[arm]={k:sum(r[k] for r in sub) for k in ('invalid','original_invalid','api_prompt_tokens','api_completion_tokens','api_refusals')}
        seconds=[r['receipt_seconds'] for r in sub if r['receipt_seconds'] is not None]
        if seconds:cost[arm]['mean_s_all_rotations']=float(np.mean(seconds))
    stats={a:{k:metric(v) for k,v in d.items()} for a,d in data.items()}
    for a in arms:
        stats[a]['families']={f:{k:[float(np.mean(s[family==f])) for s in data[a][k]] for k in ('vanilla','circular')} for f in sorted(set(family))}
    pairs={}
    for a,b in itertools.combinations(arms,2):
        by={}
        for k in ('vanilla','circular'):
            d=data[b][k]-data[a][k];by[k]=dict(delta=metric(d),wrong_to_right=(d>0).sum(axis=1).tolist(),right_to_wrong=(d<0).sum(axis=1).tolist())
        pairs[b+' minus '+a]=by
    return dict(n=len(keys),source_groups=len(uniq),arms=stats,paired=pairs,resources_first_seed=cost)


def main(run,out):
    check_seals(run)
    rows=[];results={}
    for split in ('dev','test'):
        part=join(run,split);rows.extend(part);results[split]=summarize(part)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'questions.tsv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t',lineterminator='\n');writer.writeheader();writer.writerows(rows)
    save(out/'metrics.json',results)


if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))
