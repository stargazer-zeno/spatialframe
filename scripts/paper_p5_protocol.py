"""Preregister the P5 endpoints using historical dev and the frozen P1/P3a/P4 assets.

Usage: paper_p5_protocol.py RUN. Verifies route/adapter bindings and estimates
sampling precision from historical paired dev errors. No new answers are loaded.
"""
import csv
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

from mirrorframe.io import sha256
from paper_p5_sources import TARGET, load, stamp, store

REPORT = Path('reports')
SEEDS = (20261125, 20261126, 20261127)


def precision(rows):
    groups = {}
    for group,delta in rows:
        count,total = groups.get(group,(0,0))
        groups[group] = (count+1,total+delta)
    totals = np.array(list(groups.values()))
    effect = totals[:,1].sum()/totals[:,0].sum()
    sigma = (totals[:,1]-totals[:,0]*effect).std(ddof=1)/totals[:,0].mean()
    return dict(historical_dev_groups=len(groups), historical_effect_pp=100*effect,
                approximate_95_halfwidth_pp={n:100*1.96*sigma/math.sqrt(n) for n in (300,400,500)},
                independent_groups_for_observed_effect_80pct_power=(math.ceil((2.8*sigma/effect)**2) if effect else None))


def historical_dev():
    p4=REPORT/'paper_p4_scale_9b'
    path=p4/'questions.jsonl.gz'
    assert sha256(path) == load(p4/'audit.json')['outputs'][path.name]
    pairs={}
    with gzip.open(path,'rt') as f:
        for line in f:
            row=json.loads(line)
            if row['split']!='dev':
                continue
            p=row['predictions']; y=row['gold']
            d=int(p['Init'][0]==y)-int(p['R-Marked'][0]==y)
            pairs.setdefault((row['id'],row['group']),[]).append(d)
    assert len(pairs)==556 and all(len(d)==3 for d in pairs.values())
    nine=precision([(g,np.mean(d)) for (_,g),d in pairs.items()])
    prior=REPORT/'paper_p1_baselines'
    path=prior/'questions.tsv'
    assert sha256(path)==load(prior/'manifest.json')['files'][path.name]
    pairs={}
    with path.open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['split']=='dev' and r['arm'] in ('Init','R-Marked'):
                pairs.setdefault((r['id'],r['source_group']),{}).setdefault(r['arm'],[]).append(int(r['vanilla']))
    assert len(pairs)==556 and all(len(d['Init'])==len(d['R-Marked'])==3 for d in pairs.values())
    return {'4B':precision([(g,np.mean(d['Init'])-np.mean(d['R-Marked'])) for (_,g),d in pairs.items()]), '9B':nine}


def freeze(run):
    p3=REPORT/'paper_p3a_routing'
    p4=REPORT/'paper_p4_scale_9b'
    p4cfg=load(p4/'protocol.json')
    audit=load(p4/'audit.json')
    route4=load(p3/'protocol.json')
    assert sha256(p3/'protocol.json')==load(p3/'protocol_seal.json')['protocol.json']
    nine_run=Path(audit['run'])
    eight=Path(p4cfg['upstream'])
    old_chain=Path('/root/nas/spatialframe_tasks/native-chain-replication-v1/artifacts/runs/native_chain_replication_20261124T171331Z_pengxingchen-91')
    assets={}
    def pin(path,expected=None):
        h=sha256(path)
        if expected is not None and h!=expected:
            raise ValueError('asset drift: '+str(path))
        assets[str(path)]=h
    for path in [REPORT/'paper_p0_readiness/P0_readiness.json', REPORT/'native_fallback_language_v1/assets.sha256',
                 p3/'protocol.json',p3/'policy_bank.json.gz',p4/'protocol.json',p4/'audit.json',p4/'manifest.json',
                 Path('/root/nas/model/rtmw_pose_manifest.json'),nine_run/'train_policies_seal.json',
                 eight/'binding.json',eight/'freeze.json',run/'source_protocol.json']:
        pin(path)
    for size in ('4B','9B'):
        pin(Path('/root/nas/model')/('Qwen3.5-'+size)/'.spatialframe-download.json')
    for r in load(eight/'freeze.json')['adapters']:
        pin(Path(r['adapter']),r['sha256'])
        pin(Path(r['adapter']).with_name('adapter_config.json'))
        pin(old_chain/str(r['seed'])/'policy.json')
    for s in SEEDS:
        for filename,field in [('adapter_model.safetensors','adapter_sha256'),('adapter_config.json','config_sha256')]:
            pin(nine_run/str(s)/'adapter'/filename,audit['adapters'][str(s)][field])
    for name,h in audit['heads'].items():
        pin(nine_run/'heads'/name,h)
    for worker in ('paper_p1_direct','paper_p1_ablate','paper_p1_recount','paper_p1_evidence','paper_p3a_policy',
                   'paper_p4_chain','native_joint_evidence','native_semantic_evidence','native_answer_rl'):
        pin(Path('scripts')/(worker+'.py'))
    for name in ['native_gain_gate','fixed_tools']:
        pin(Path('src/mirrorframe')/(name+'.py'))
    p0=load(REPORT/'paper_p0_readiness/P0_readiness.json')
    routes={}
    for size,cfg in [('4B',route4),('9B',p4cfg['routing'])]:
        configs=cfg['configs']
        routes[size]=dict(picks=cfg['picks'], same_lambda_ce={n:'CE'+v[2:] for n,v in cfg['picks'].items()},
                          point_config_sha256=assets[str(p3/'protocol.json' if size=='4B' else p4/'protocol.json')])
        if size=='4B':
            matched=cfg['train_matched']
            routes[size]['rate_matched']={k:{m:r['rate'] for m,r in by.items()} for k,by in matched.items()}
        else:
            oof=load(nine_run/'heads/oof.json')
            rate=lambda k:sum(v['rate'] for v in oof[k])/len(oof[k])
            routes[size]['rate_matched']={
                label:{family:min((k for k in oof if k.startswith(family+':')),key=lambda k:abs(rate(k)-rate(point)))
                       for family in ('CE-budget','Entropy','Margin')} for label,point in cfg['picks'].items()}
        assert all(configs[str(seed)]['k']>0 for seed in SEEDS)
    store(run/'method_freeze.json',dict(stage='P5',utc=stamp(),status='protocol only, final inputs pending human release',
        target=TARGET, planning=historical_dev(), historical_precision_assumption='same paired dispersion as dev, independent groups; subgroup mix and attrition may change precision',
        arms=['Zero-Shot Direct','SFT-Single','SFT-Cyclic','RO','R-Marked','Init','Always-Call','RL at both frozen points',
              'same-lambda CE','budget-matched CE','matched entropy and margin','Strong API Direct'],
        backbones=['Qwen3.5-4B','Qwen3.5-9B'],sft_seeds=SEEDS, routes=routes,
        geometry='existing explicit DINO/RTMW and grounded foot selector; collect real observations for new photos once and share across comparable arms',
        tool_assets=[v for v in p0['model_files'] if 'Qwen' not in v['path']],no_p3b=True, no_zoom=True,
        strong_api=dict(model='gemini-3.8-flash',temperature=0,max_tokens=256,
            prompt='Answer with the option letter only.', primary='strict single option letter per sealed P1 Gemini comparison',
            secondary='exact full option text; keep invalids and refusals',real_request_id_and_returned_version=True),
        machine_author='gpt-4.1, separated from preregistered strong direct baseline', assets=assets,
        metrics=dict(primary='body original-order Init minus R-Marked, per backbone',other=['Init minus SFT-Cyclic','Init minus strong API',
            'RL cost vs Init and matched CE','body per-family','screen paired diagnostic separately'],
            bootstrap='paired resampling of verified event/source groups, 2000 draws, seed 20260920',
            circular='physically evaluate each cyclic shift, all must be correct',failure='tool failure retains question; fallback to raw; missing endpoint scores wrong',
            denominator='all human-released unique body questions; screen pair is never an additional body question'),
        blinding='independent assessors and adjudication; hold private gold separately. Freeze approved IDs/groups and all blind arm receipts before opening scores.',
        commercial_cost='record actual request, token, returned model and failure counts; fee only when independently metered',
        analysis='no tuning on P5; compare three paired seeds, record wrong-to-right/right-to-wrong and route rates; disclose ambiguous exclusions'))


if __name__=='__main__':
    freeze(Path(sys.argv[1]))
