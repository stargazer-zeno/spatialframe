"""Build the manuscript's booktabs tables and scalar macros from frozen reports.

Run with spatialframe Python. An optional output directory supports independent rebuilds.
"""
import json
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
DIRS = [next((ROOT / 'reports').glob(f'v3_s{i}_*')) for i in range(6)]
DIRECT, DET, GEO, DUAL, CE, BAL = (
    'Direct-Cyclic', 'SymPL-Det', 'UP-SymPL-Geo', 'S2-Dual-Stream',
    'CE-Budget-Aligned', 'SymGuard-RL-Balanced')
FULL = BAL + '-NoEarlyExit'
HIGH = 'SymGuard-RL-High'
SHORT = {DIRECT:'RGB', DET:'Det', GEO:'Geo', DUAL:'Dual', CE:'CE',
         BAL:'Balanced', FULL:'Full', HIGH:'High'}
FAULTS = ['clean', 'azimuth_45', 'azimuth_90', 'azimuth_135', 'azimuth_180',
          'depth_swap', 'wrong_box', 'remove']


def read(stage, name):
    return json.loads((DIRS[stage] / (name+'.json')).read_bytes())


def pct(value):
    return f'{100*value:.2f}'


def effect(record):
    lo, hi = record['ci']
    return f"{100*record['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def tabular(headers, rows):
    lines = [r'\begin{tabular}{@{}l'+'r'*(len(headers)-1)+r'@{}}\toprule',
             ' & '.join(headers)+r'\\ \midrule']
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(row)
        lines.append(' & '.join(map(str,row))+r'\\')
    return '\n'.join(lines+[r'\bottomrule\end{tabular}'])


def build(out=PAPER):
    folder = out/'tables'
    folder.mkdir(parents=True, exist_ok=True)
    metrics = read(4,'metrics')
    supplement = read(4,'supplement')
    latency = read(5,'latency_metrics')
    models = list(metrics)
    numbers = {}
    def save(name, headers, rows):
        (folder/(name+'.tex')).write_text(tabular(headers, rows)+'\n')

    def scores(name, cohorts, methods=(DIRECT,DET,GEO,DUAL,CE,BAL)):
        rows = []
        for label,key in cohorts:
            cells = [m['macro'] if key=='macro' else m['cells'][key] for m in metrics.values()]
            count = len(cohort_names) if key=='macro' else cells[0]['methods'][DIRECT]['n']
            rows.append([label, f'{count:,}']+[' / '.join(pct(c['methods'][a]['accuracy']) for c in cells)
                                                    for a in methods])
        save(name,['Population','$n$']+[SHORT[a] for a in methods],rows)

    cohort_names = ['3DSRBench','COMFORT','MirrorQA/test','CV-Bench','BLINK','P5-CrossConsensus']
    scores('tab1_allocentric',[(k.split('/')[-1],k) for k in ('3DSRBench','3DSRBench/FlipEval','COMFORT','COMFORT/Trajectory12')])
    scores('tab2_body_p5',[(label,key) for label,key in [
        ('Human','MirrorQA/test/Human-2'),('Animal','MirrorQA/test/Animal-4'),('MirrorQA test','MirrorQA/test'),
        ('Consensus body','P5-CrossConsensus/body'),('Consensus screen','P5-CrossConsensus/screen'),
        ('Consensus pair','P5-CrossConsensus/Pair'),('P5-312 all','P5-312'),('P5-312 pair','P5-312/Pair')]])
    scores('tab3_ego_summary',[('CV-Bench','CV-Bench'),('Multiple','CV-Bench/multi_instance_ambiguous'),
        ('Remaining','CV-Bench/single_instance_grounded'),('BLINK','BLINK'),('Multi-view','BLINK/Multi-view_Reasoning'),
        ('Depth','BLINK/Relative_Depth'),('Spatial','BLINK/Spatial_Relation'),('Micro (union)','Micro9349'),
        ('Micro (CC)','Micro9096'),('Macro','macro')])
    rows = []
    ablations = []
    s3 = read(3,'metrics')
    for model,size in zip(models,['Seven','Four']):
        cells = metrics[model]['cells']
        union = cells['Micro9349']
        for ref, tag in [(DIRECT,'RGB'),(DET,'Det'),(CE,'CE')]:
            diff = union['differences'][BAL+' vs '+ref]
            numbers[size+tag] = effect(diff)
        rows.append([('7B' if size=='Seven' else '4B'),*(effect(union['differences'][BAL+' vs '+ref]) for ref in [DIRECT,DET,CE]),
                     f"{union['methods'][BAL]['mean_cost']:.3f}"])
        bal = union['methods'][BAL]
        numbers.update({size+'Acc':pct(bal['accuracy']),size+'Macro':pct(metrics[model]['macro']['methods'][BAL]['accuracy']),
                        size+'Save':pct(bal['saved_per_tier2'])})
        ablations.append([('7B' if size=='Seven' else '4B'),effect(s3[model]['train']['all'][BAL+' vs '+CE]),
                          effect(union['differences'][BAL+' vs '+CE]),
                          effect(cells['CV-Bench/multi_instance_ambiguous']['differences']['S2-valid-3d vs S2-Dual-Stream']),
                          f"{bal['saved']:,}/{bal['actions'][2]:,}"])
    save('budget',['Base','vs RGB (pp)','vs Det (pp)','vs CE (pp)','Cost'],rows)
    save('tab4_ablations',['Base','OOF vs CE','Union vs CE','Gate vs Dual (multi)','Skipped / selected'],ablations)
    pose = supplement['models'][models[0]]['pose']
    rows=[]
    for key,label in [('Pose/3DSRBench/all','Detected human/animal'),('Pose/3DSRBench/antipodal','Polarity branch'),
                      ('Pose/MirrorQA-test/all','MirrorQA test')]:
        r=pose[key]
        rows.append([label,r['n'],r['raw_correct'],r['fused_correct'],r['helped'],r['harmed'],
                     effect(dict(delta=r['net']/r['n'],ci=r['ci']))])
    save('pose',['Reference','$n$','Raw','Fused','Fixed','Lost','Paired pp'],rows)
    scores('tab5_faults',[(s.replace('azimuth_', '').replace('_',' '),'3D300/'+s) for s in FAULTS],(DIRECT,DET,GEO,BAL))
    rows=[]
    for frame in ['all','F_BODY','F_CAM','F_ALLO','F_XVIEW']:
        for a in [DIRECT,DET,FULL,HIGH,BAL]:
            r=latency['metrics'][frame][a]
            def speed(ref):
                c=r['compared_to'][ref]
                return '{:.3f} [{:.3f}, {:.3f}]'.format(c['speedup'],*c['speedup_ci95'])
            rows.append([frame.removeprefix('F_'),SHORT[a],*[f'{r[k]:.1f}' for k in ['mean_ms','p50_ms','p95_ms']],
                        speed(DET),speed(FULL)])
    save('tab6_latency',['Frame','Arm','Mean','P50','P95','vs Det','vs Full'],rows)
    subs=[k for k in metrics[models[0]]['cells'] if k.startswith('3DSRBench/') and '_' in k]
    scores('categories',[(k.split('/')[-1].replace('multi_object_','').replace('_',' '),k) for k in subs])
    rows=[]
    for k in s3[models[0]]['train']:
        if k.startswith('F_'):
            rows.append([k.replace('F_','').replace('_',' '),*(effect(s3[m]['train'][k][BAL+' vs '+CE]) for m in models)])
    save('oof',['OOF cohort','7B vs CE (pp)','4B vs CE (pp)'],rows)
    common = latency['metrics']['all'][BAL]
    save('clocks',['Clock','Mean ms','P50 ms','P95 ms'],[[k.replace('_',' '),*[f'{r[v]:.2f}' for v in ['mean_ms','p50_ms','p95_ms']]] for k,r in common['components'].items()])
    device=latency['device']
    save('memory',['Resident phase','Peak MiB'],device['stage_peak_vram_mib'].items())
    numbers.update(Union=f"{bal['n']:,}",Inventory=f"{sum(read(0,'independent_recount')['counts'].values()):,}",
                   Oof=f"{read(2,'seal')['training_examples']:,}", Draws=f"{read(4,'seal')['bootstrap']['draws']:,}",
                   Peak=f"{device['peak_vram_mib']:,}",Lower=f"{device['lower_bound_mib']/1024:.2f}",
                   Confidence=next(k.removeprefix('speedup_ci') for k in common['compared_to'][DET] if k.startswith('speedup_ci')), Trials=common['n'], Slower=f"{common['compared_to'][DET]['difference_ms']:.1f}",
                   Speed=f"{common['compared_to'][FULL]['speedup']:.3f}", Aliases=supplement['p5_alias_gold_disagreements'],
                   Gain=pct(latency['pareto'][BAL]['accuracy_9349']-latency['pareto'][DET]['accuracy_9349']),
                   Checks=f"{sum(len(v['cells']['Micro9349']['methods'][BAL]['per_seed'])*(read(3,'seal')['official']+read(3,'seal')['dev_extra']+read(3,'seal')['external_extra']) for v in metrics.values()):,}")
    for model,size in zip(models,['Seven','Four']):
        cells=metrics[model]['cells']
        def change(cohort,system,ref):
            return pct(cells[cohort]['differences'][system+' vs '+ref]['delta'])
        numbers[size+'BodyGain']=change('MirrorQA/test',GEO,DET)
        numbers[size+'CameraGain']=change('CV-Bench',BAL,DUAL)
        numbers[size+'CameraLoss']=change('CV-Bench',BAL,DIRECT)
    entity=metrics[models[0]]['error_buckets']['entity']
    er=entity['methods'][BAL]
    numbers.update(Entity=entity['n'],Repaired=er['sympl_wrong']-er['remaining'],Added=er['new_errors'])
    # Distinguish singleton agreement from invalid-geometry RGB fallback.
    import numpy as np
    run = Path(read(3,'seal')['run'])
    grouped = json.loads((Path(read(4,'seal')['run'])/'unit_index.json').read_bytes())
    public_root = Path(read(4,'qualitative_cases')[0]['assets'][0]['path']).parents[2]
    gold = {r['id']:r['answer_index'] for r in map(json.loads,(public_root/'sealed_gold/3DSRBench.jsonl').read_bytes().splitlines())}
    faults = {r['parent']:r for r in json.loads((run/'blind/faults.json').read_bytes()) if r['kind']=='azimuth_180'}
    rows=[]
    for model,size in zip(models,['Seven','Four']):
        counts=np.zeros(4,dtype=int)
        for seed in read(4,'seal')['bootstrap']['synchronized_policy_seeds']:
            policy_dir=run/'policies'/model/str(seed)
            with np.load(policy_dir/'blind.npz') as archive:
                predictions=archive[BAL]
            for ((index,uid),) in grouped['3D300/azimuth_180']:
                pred,action,early,_=predictions[index]
                if pred==gold[uid]:
                    continue
                r=faults[uid]
                invalid=r['proposal'] is None or bool(set(r['flags']) & {'missing_entity','multi_instance_ambiguous','unsupported_predicate'})
                kind=(0 if invalid else 1) if early else (2 if action==2 else 3)
                counts[kind]+=1
        rows.append([model.split('-')[-1] if size=='Four' else '7B',*counts,sum(counts)])
        numbers[size+'Locks']=str(counts[1])
        numbers[size+'FaultErrors']=str(sum(counts))
    save('fault_paths',['Base','Invalid exit','Agreement exit','Dual called','Other tier','All errors'],rows)
    (out/'numbers.tex').write_text(''.join(r'\newcommand{\sg'+k+'}{'+str(v)+'}\n' for k,v in numbers.items()))

    def translate(match):
        key=match[1]
        if not key.startswith('table:'):
            return str(numbers[key])
        rows=[]
        for line in (folder/(key[6:]+'.tex')).read_text().splitlines():
            if ' & ' in line:
                cols=line.split(r'\\')[0].replace('$n$','n').split(' & ')
                rows.append('| '+' | '.join(cols)+' |')
                if len(rows)==1:
                    rows.append('| '+' | '.join(['---']*len(cols))+' |')
        return '\n'.join(rows)
    template=(PAPER/'manuscript_zh.md.in').read_text()
    (out/'manuscript_zh.md').write_text(re.sub(r'\{\{([\w:]+)\}\}',translate,template))


if __name__=='__main__':
    build(Path(sys.argv[1]) if len(sys.argv)>1 else PAPER)
