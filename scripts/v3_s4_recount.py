"""Independently recount S4 accuracy scalars and selected paired CIs. Usage: RUN.

Joins original S0 protocol IDs to the frozen S3 array axes. Rebuilds grouped
units directly from release metadata and checks the S1/S2 expert predictions.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from v3_s4_evaluate import (ASSETS, BAL, BASES, DET, DIRECT, DUAL, GATE, GEO, HIGH,
                            INVALID, METHODS, MODELS, RAW, REPORT, ROOT, S1, S2, S3,
                            SEEDS, preflight, write)


def read(path):
    return json.loads(path.read_bytes())


def axes(pub, gold, ordered, aliases, raw):
    indices = {r['id']:i for i,r in enumerate(ordered)}
    sample = set(read(S3/'blind/sample.json')['ids'])
    units = defaultdict(lambda: defaultdict(list))
    for u,p in pub.items():
        rep = aliases.get(u,u)
        if rep+'-clean' not in indices:
            continue
        i = indices[rep+'-clean']
        r = ordered[i]
        g = gold[u]
        b,s = p['benchmark'],p['subset']
        def add(key, unit=u, pos=i):
            units[key][unit].append((pos,u))
        if b.startswith('P5'):
            add(b)
            add(b+'/'+s)
            if g['pair_id'] is not None:
                add(b+'/Pair',g['pair_id'])
            if b=='P5-CrossConsensus':
                add('Micro9096')
            if u==rep:
                add('Micro9349')
                if s=='body':
                    add('Pose/P5-Body-unique')
            continue
        if (b,s)!=('MirrorQA','dev'):
            add('Micro9096')
            add('Micro9349')
        add(b+'/'+s)
        if b!='MirrorQA':
            add(b)
        if b=='MirrorQA' and s=='test':
            add('Pose/MirrorQA-test')
            add('MirrorQA/test/'+{2:'Human-2',4:'Animal-4'}[len(p['options'])])
        if b=='COMFORT':
            add('COMFORT/Trajectory12',(s,g['trajectory']))
        if b=='3DSRBench':
            add('3DSRBench/'+{'3DSRBench':'COCO','HSSD':'HSSD'}[g['source']])
            add('3DSRBench/FlipEval',(g['source'],g['flip_pair_id']))
            if raw[u]['ref_category'] in {'person','human','animal'} and raw[u]['frame']=='F_ALLO':
                add('Pose/3DSRBench')
        if b=='CV-Bench':
            cut = 'multi_instance_ambiguous' if 'multi_instance_ambiguous' in r['flags'] else 'single_instance_grounded'
            if cut=='single_instance_grounded' and r['proposal'] is not None:
                add(b+'/grounded575')
            add(b+'/'+cut)
            add(b+'/'+s+'/'+cut)
            if s=='Relation':
                add(b+'/Relation/'+g['source'])
        if u in sample or (b,s)==('MirrorQA','dev'):
            add(('3D300' if u in sample else 'Body556')+'/clean')
    for i,r in enumerate(ordered):
        if r['kind']=='clean':
            continue
        u = r['parent']
        key = ('3D300/' if u in sample else 'Body556/')+r['kind']
        units[key][u].append((i,u))
        if ordered[indices[u+'-clean']]['proposal']!=r['proposal']:
            units[key+'/changed'][u].append((i,u))
    flip = units['3DSRBench/FlipEval']
    for k in list(flip):
        if len(flip[k])==1:
            del flip[k]
    return units


def recount(run):
    seals = preflight()
    tables = []
    for prefix in ('public_inputs','sealed_gold'):
        table = {}
        for name,expected in seals[0]['manifests'].items():
            if name.startswith(prefix+'/'):
                data = (ASSETS/name).read_bytes()
                assert hashlib.sha256(data).hexdigest()==expected
                table.update((r['id'],r) for r in map(json.loads,data.splitlines()))
        tables.append(table)
    pub,gold = tables
    rows = read(S2/'eval.json')+read(S3/'blind/faults.json')
    order = read(S3/'blind/order.json')
    by_id = {r['id']:r for r in rows}
    rows = [by_id[u] for u in order]
    raw = read(run/'raw_geometry.json')
    alias = read(ROOT/'reports/v3_s1_up_sympl/protocol_eval_v3.json')['p5_aliases']
    units = axes(pub,gold,rows,alias,raw)
    metrics = read(REPORT/'metrics.json')
    tolerance = 1e-12
    checked = 0
    for model in MODELS:
        cells = metrics[model]['cells']
        assert cells.keys()==units.keys()
        from v3_s3_symguard_rl import expert_inputs, baseline
        seed_acc = defaultdict(list)
        for k,seed in enumerate(SEEDS):
            deploy = seed if model=='Qwen3.5-4B' else SEEDS[0]
            bundle = expert_inputs(S3,model,'eval',deploy)
            experts = baseline(bundle)
            with np.load(S3/'policies'/model/str(seed)/'blind.npz') as z:
                pred = {m:z[m][:,0] for m in METHODS}
                for m,v in experts.items():
                    np.testing.assert_array_equal(v[:,0],pred[m])
                np.testing.assert_array_equal(pred[BAL],z[BAL+'-NoEarlyExit'][:,0])
            pred[GATE] = [pred[DUAL if r['proposal'] is not None and INVALID.isdisjoint(r['flags']) else DIRECT][j]
                          for j,r in enumerate(rows)]
            pred[RAW] = [raw.get(r['parent'],{}).get('raw') for r in rows]
            for name,grouped in units.items():
                for m,cell in cells[name]['methods'].items():
                    successes = sum(all(pred[m][i]==gold[u]['answer_index'] for i,u in unit)
                                    for unit in grouped.values())
                    value = successes/len(grouped)
                    assert len(grouped)==cell['n'] and abs(value-cell['per_seed'][k])<=tolerance
                    seed_acc[name,m].append(value)
                    checked += 1
        for (name,m),v in seed_acc.items():
            cell = cells[name]['methods'][m]
            assert round(sum(v)*cell['n']) == cell['correct']
            assert abs(np.mean(v)-cell['accuracy'])<=tolerance and abs(np.std(v,ddof=1)-cell['sd'])<=tolerance
        for m,data in metrics[model]['macro']['methods'].items():
            rates = np.mean([seed_acc[b,m] for b in BASES],axis=0)
            np.testing.assert_allclose(data['per_seed'],rates,atol=tolerance,rtol=0)
        from v3_s3_recount import grouped_ci
        for key in ['Micro9096','Micro9349','3D300/azimuth_180','MirrorQA/test','CV-Bench']:
            totals = defaultdict(int)
            gs = {}
            for seed in SEEDS:
                with np.load(S3/'policies'/model/str(seed)/'blind.npz') as z:
                    l,r = z[HIGH][:,0],z[DIRECT][:,0]
                    for unit in units[key].values():
                        [(i,u)] = unit
                        totals[u] += int(l[i]==gold[u]['answer_index'])-int(r[i]==gold[u]['answer_index'])
                        gs[u] = pub[u]['source_group']
            ci = grouped_ci(list(totals.values()),[gs[u] for u in totals],True)/len(SEEDS)
            np.testing.assert_allclose(ci,cells[key]['differences'][HIGH+' vs '+DIRECT]['ci'],atol=tolerance,rtol=0)
        check_supplement(run,units,rows,gold,raw,model)
    receipt = dict(outputs={f:sha(REPORT/f) for f in ('metrics.json','supplement.json','qualitative_cases.json')},
                   source_seals_verified=4, per_seed_accuracy_checks=checked,paired_CIs=10,
                   tolerance=tolerance, early_exit_prediction_differences=0,
                   denominators={k:len(v) for k,v in units.items()},evidence_verified=False)
    write(REPORT/'independent_recount.json',receipt)


def check_supplement(run, units, rows, gold, raw, model):
    supplement = read(REPORT/'supplement.json')['models'][model]
    branch = read(run/'antipodal_branch.json')
    for path, cell in supplement['pose'].items():
        key, subset = path.rsplit('/',1)
        counts = [0,0,0,0,0]
        for [(i,u)] in units[key].values():
            parent = rows[i]['parent']
            if subset=='antipodal' and not branch[parent]:
                continue
            before = raw[parent]['raw']==gold[u]['answer_index']
            after = rows[i]['proposal']==gold[u]['answer_index']
            counts = [a+int(b) for a,b in zip(counts,(1,before,after,after and not before,before and not after))]
        assert counts==[cell[k] for k in ('n','raw_correct','fused_correct','helped','harmed')]
    angles = defaultdict(list)
    for [(i,u)] in units['COMFORT'].values():
        angles[gold[u]['rotation_deg']%360].append((i,gold[u]['answer_index']))
    for m in METHODS:
        by_seed = []
        for seed in SEEDS:
            with np.load(S3/'policies'/model/str(seed)/'blind.npz') as z:
                answers=z[m][:,0]
            by_seed.append([sum(answers[i]==y for i,y in angles[k])/len(angles[k]) for k in sorted(angles)])
        cell=supplement['angle'][m]
        np.testing.assert_allclose(np.mean(by_seed,axis=0),cell['per_angle_accuracy'],atol=1e-12,rtol=0)
        assert abs(np.var(by_seed,axis=1).mean()-cell['variance_of_12_angle_accuracies'])<=1e-12


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal_delivery(run):
    """Bind the completed recount, tests, reports, sources and CPU-derived files."""
    receipt=read(REPORT/'independent_recount.json')
    assert receipt['early_exit_prediction_differences']==0
    for name, expected in receipt['outputs'].items():
        assert sha(REPORT/name)==expected
    log=(REPORT/'unittest.log').read_text()
    assert '\nOK\n' in log and 'Ran ' in log
    expected=('README.md','metrics.json','supplement.json','qualitative_cases.json','independent_recount.json','unittest.log')
    from v3_s4_evaluate import PINS
    data=dict(status='scored_and_recounted',heldout_gold_opened=True,prior_seals=PINS,
              inference_source='S1/S2/S3 sealed matrices',checkout_base='901c3ddd0e50761fc802fc5f1ccceab509c0f813',
              bootstrap=dict(draws=2000,seed=20260920,unit='source_group',synchronized_policy_seeds=SEEDS),
              cpu_only=True,run=str(run.resolve()),evidence_verified=False,
              reports={name:sha(REPORT/name) for name in expected},
              derived={name:sha(run/name) for name in ('unit_index.json','preflight.json','raw_geometry.json','antipodal_branch.json')},
              code={p:sha(ROOT/p) for p in ('scripts/v3_s4_evaluate.py','scripts/v3_s4_recount.py','tests/test_v3_s4_benchmark_eval.py')})
    write(REPORT/'seal.json',data)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--seal',action='store_true')
    args=parser.parse_args()
    (seal_delivery if args.seal else recount)(args.run)
