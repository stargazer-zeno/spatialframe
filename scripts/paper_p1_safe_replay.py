"""Replay a conservative local reader on sealed dev logits. Usage: RUN REPORT_DIR.

Only dev public inputs, sealed observations, physical scores and dev labels enter
this sensitivity calculation. Writes separate predictions and failure counts.
"""
from collections import Counter
from pathlib import Path
import sys
from eval_native_gain_gate import labels
from native_chain_scores import rotations, SEEDS
from paper_p1_ablate import aligned,gate,text_body,OLD
from paper_p1_cost import disposition
from paper_p1_direct import digest,save
from paper_p1_evidence import read
from paper_p1_local_readout import safe_prediction


def replay(run,out):
    folder=run/'pure_local'
    items=read(run/'dev.json')
    gold=labels('dev',{r['id']:len(r['options']) for r in items})
    records={}
    reasons=Counter()
    obs_seal=read(folder/'seal.json')
    for item in items:
        k=item['id']
        p=folder/'records'/(k+'.json')
        assert digest(p)==obs_seal[p.name]
        records[k]=d=read(p)
        reasons[disposition(folder,k,d) if d['asked'] else 'skipped_all_seeds']+=1
    results={}
    for seed in SEEDS:
        policy=gate.Policy.from_dict(read(OLD/str(seed)/'policy.json'))
        root=folder/str(seed)
        seal=read(root/'seal.json')
        bank=run/'ablation_inputs'/str(seed)/'dev.json'
        assert digest(bank)==read(run/'ablation_inputs/seal.json')[str(bank.relative_to(run))]
        rows=[]
        for it,rec in zip(items,read(bank),strict=True):
            k=it['id']
            p=root/'rows'/(k+'.json')
            assert k==rec['id'] and digest(p)==seal[p.name]
            old=read(p)
            raw=[v['direct'] for v in rec['values']]
            preds=[]
            for shift,order,opts in rotations(it['options']):
                m=aligned(old['marked_scores'],shift) if old['available'] else None
                preds.append(order[safe_prediction(opts,aligned(raw,shift),m,records[k])])
            direct=aligned(raw,0)
            mark=aligned(old['marked_scores'],0) if old['available'] else None
            raw_pred=gate.public_raw_choice(direct,[text_body(o) for o in it['options']])
            visual=gate.predict_one(policy,direct,lambda:mark,raw_choice=raw_pred).pred
            rows.append(dict(raw=raw_pred,visual=visual,id=k,gold='ABCD'.index(gold[k]['answer']),predictions=preds,archived=old['predictions']))
        results[seed]=dict(n=len(rows),vanilla=sum(r['predictions'][0]==r['gold'] for r in rows),
            circular=sum(all(v==r['gold'] for v in r['predictions']) for r in rows),rows=rows)
    save(out/'safe_local_dev.json',dict(reasons=dict(reasons),seeds=results))


if __name__=='__main__': replay(Path(sys.argv[1]),Path(sys.argv[2]))
