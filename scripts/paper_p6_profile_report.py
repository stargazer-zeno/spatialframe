"""Validate uncached P6c measurements and aggregate real system costs by arm.

Usage: RUN. Every policy/seed must cover the same 100 items and have item-local
receipts. Report latency distributions, paired differences and actual token usage.
"""
from pathlib import Path
import sys
import numpy as np
from mirrorframe.io import sha256
from paper_p1_direct import INPUT
from paper_p1_metrics import GOLD
from paper_p5_final_score import bootstrap
from paper_p5_sources import load,rows,store


def summarize(run):
    protocol=load(run/'protocol.json')
    ids=load(run/'profile_ids.json')
    source={r['id']:r['source_group'] for r in load(INPUT/'dev.json')}
    ci=bootstrap([source[k] for k in ids])
    preflight=load(run/'live_router_preflight.json')
    records=[]
    bindings={}
    for seed in protocol['seeds']:
        seal,=(run/'live'/str(seed)).glob('*/seal.json')
        folder=seal.parent
        assert sha256(folder/'measurements.jsonl')==load(seal)['rows'] and sha256(folder/'binding.json')==load(seal)['binding']
        bindings[str(seed)]=sha256(seal)
        rr=rows(folder/'measurements.jsonl')
        expected={(i,a) for i in ids for a in protocol['p6c']['arms']}
        assert len(rr)==len(expected) and expected=={(r['id'],r['arm']) for r in rr}
        for r in rr:
            if not r['call']:
                assert not any(r[k] for k in ('attempts','locator_s','api_seconds','pose_s','detector_s'))
            assert r['visual_tokens']>0 and r['text_tokens']>0 and r['wall_seconds']>0
        records.append({(r['id'],r['arm']):r for r in rr})
    gold={r['id']:ord(r['answer'])-65 for r in rows(GOLD/'val_gold.jsonl')}
    result={}
    walls={}
    for arm in protocol['p6c']['arms']:
        sub=[bank[k,arm] for bank in records for k in ids]
        assert arm=='Balanced-Pareto' or all(r['call']==(arm=='Always-Call') for r in sub)
        times=np.array([r['wall_seconds'] for r in sub]).reshape(len(records),len(ids))
        walls[arm]=times
        totals={k:sum(r[k] for r in sub) for k in ('call','attempts','api_seconds','prompt_tokens','completion_tokens',
            'usage_receipts','visual_tokens','text_tokens','locator_s','detector_s','pose_s')}
        result[arm]=dict(measured_runs=len(sub),total_wall_seconds=float(times.sum()),mean_seconds=float(times.mean()),
                         p50_seconds=float(np.percentile(times,50)),p95_seconds=float(np.percentile(times,95)),
                         device_peak_bytes=max(r['device_peak_sampled'] for r in sub),
                         torch_peak_allocated_bytes=max(r['cuda_peak_allocated'] for r in sub),
                         correct_by_seed=[sum(bank[k,arm]['prediction']==gold[k] for k in ids) for bank in records],totals=totals)
    diffs={base:dict(delta_mean_seconds=float((walls['Balanced-Pareto']-walls[base]).mean()),
                     ci95_seconds=(np.array(ci(walls['Balanced-Pareto']-walls[base]))/100).tolist())
           for base in ('Always-Skip','Always-Call')}
    parity={}
    for seed,bank in zip(protocol['seeds'],records,strict=True):
        expected=preflight['results'][str(seed)]['actions']
        mismatch=[key for key in ids if bank[key,'Balanced-Pareto']['call']!=expected[key]]
        parity[str(seed)]=dict(checked=len(ids),mismatches=mismatch)
    store(run/'live/metrics.json',dict(arms=result,balanced_minus=diffs,bindings=bindings,
                                      live_action_parity=parity,preflight=sha256(run/'live_router_preflight.json'),
                                      device_peak_sampling_ms=50,dollars=None,
                                      fee_note='no independent per-request billing ledger; report actual tokens'))


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
