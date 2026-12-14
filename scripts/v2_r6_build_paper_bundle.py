"""Build the final paper tables and Pillow figures from authenticated stage metrics.

Run with the latency RUN as argument. Both R5 and P6c-v2 must be sealed.
Outputs appear together in a new reports/v2_paper_final_bundle directory.
"""
import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont
from v2_r5_collect_and_forward import (ANCHORS, PUBLIC_SHA, R2, ROOT, SEEDS, SIZES, blind_paths,
    checked, digest, forward_paths, load, methods, require, write)
from v2_r6_latency_probe import ARMS, population, sample, summarize

NAMES = ('Table1_Main_Results','Table2_Component_Ablation','Table3_DualFrame_Paired',
         'Table4_Causal_Fault_Robustness','Table5_System_Latency_Cost','Table6_RL_Diagnosis')
FIGURES = ('Figure1_Cost_Accuracy_Pareto.png','Figure2_DualFrame_and_Fault_Robustness.png')
OUTPUT = ROOT/'reports/v2_paper_final_bundle'
HEAD = ('Source','Population','Method or contrast','Measure','Value')


def check_files(folder, manifest):
    require(bool(manifest), f'empty file inventory in {folder}')
    for name, sha in manifest.items():
        require(not Path(name).is_absolute() and '..' not in Path(name).parts, 'unsafe seal path')
        checked(folder/name, sha)


def sources(latency, reports):
    from v2_r4_recount import labels
    import json
    r5 = reports/'v2_r5_blind_consensus'
    # Check both gates before reading any older evidence.
    m5 = load(r5/'metrics.json')
    lm = load(latency/'latency_metrics.json')
    data, fingerprints = {}, {}
    for i,stage in enumerate([*ANCHORS, r5.name]):
        folder = reports/stage
        seal_sha = digest(folder/'seal.json')
        seal = load(folder/'seal.json', ANCHORS.get(stage, m5['seal']))
        recount = load(folder/'independent_recount.json')
        name = 'metrics.json' if i else 'R0_readiness.json'
        metrics_sha = recount['metrics_sha256'] if i else seal[name]
        data[i] = load(folder/name, metrics_sha)
        field = ('seal_sha256','blind_seal_sha256','blind_sha256','blind_sha256','seal_sha256','blind_sha256')[i]
        require(recount[field] == seal_sha, f'R{i} recount seal')
        fingerprints[stage] = dict(seal=seal_sha, metrics=metrics_sha, recount=digest(folder/'independent_recount.json'))
        if i == 0:
            check_files(folder, seal)
            continue
        run = R2 if i == 2 else ROOT/load(folder/'protocol.json')['run']
        checked(run/'blind/seal.json', seal_sha)
        if i in (1,4):
            checked(run/'protocol.json', seal['protocol'])
            check_files(run, seal['files'])
            if i == 4:
                check_files(run, seal['fits'])
        elif i == 5:
            require(recount['verified'] and seal['upstream'] == ANCHORS and
                    seal['public'] == PUBLIC_SHA and set(seal['files']) == blind_paths(), 'R5 seal axes')
            forward = load(run/'forward/manifest.json', seal['forward'])
            require(set(forward)==forward_paths() and forward['public_manifest.json']==PUBLIC_SHA, 'R5 forward axes')
            check_files(run, forward)
            check_files(run, seal['files'])
        else:
            check_files(run, seal)
            if i == 3:
                check_files(run, load(run/'corpus_seal.json'))
    ls = load(latency/'seal.json')
    require(set(ls)=={'latency_metrics.json','blind_seal.json'}, 'latency seal')
    check_files(latency, ls)
    blind = load(latency/'blind_seal.json')
    require(set(blind)=={'protocol.json','sample.json','trials.jsonl'}, 'latency blind seal')
    check_files(latency, blind)
    protocol = load(latency/'protocol.json')
    require(protocol['sample_sha256']==blind['sample.json'] and protocol['gpu']==lm['gpu']
            and protocol['r5_metrics_sha256']==fingerprints[r5.name]['metrics']
            and protocol['upstream']=={k:ANCHORS[k] for k in list(ANCHORS)[2:]}
            and protocol['seeds']==list(SEEDS) and protocol['arms']==list(ARMS), 'latency protocol binding')
    rows, sha = population()
    manifest = load(latency/'sample.json')
    require(manifest == dict(sample(rows), public_sha256=sha), 'latency sample mismatch')
    trials = list(map(json.loads, (latency/'trials.jsonl').read_bytes().splitlines()))
    widths = {r['id']:len(r['options']) for r in rows}
    require(all(type(t['prediction']) is int and 0<=t['prediction']<widths[t['id']] for t in trials),
            'latency prediction axis')
    require('3090' in lm['gpu'] and lm['arms']==summarize(trials, manifest['ids'], labels('dev')), 'latency recount')
    data[6] = lm['arms']
    fingerprints['P6c-v2'] = dict(seal=digest(latency/'seal.json'), metrics=ls['latency_metrics.json'])
    history, bindings = historical_sources(reports)
    data.update(history)
    fingerprints.update(bindings)
    return data, fingerprints


def historical_sources(reports):
    data = {}
    old = reports/'paper_p6_mechanisms'
    h = load(old/'manifest.json','cef2be8dec3d6437ebe160f989be8d91d1f617a07f8cded369902ca6709aaeaa')['files']['metrics.json']
    data['P6'] = load(old/'metrics.json', h)
    grpo = reports/'interactive_grpo_v2/official_metrics.json'
    fallback = ROOT.parent/'native-joint-evidence-v1/artifacts/runs/native_fallback_official_20261129T151141Z_pengxingchen-91/metrics.json'
    data['GRPO'] = load(grpo,'222b5b98873778426eb461899ec19210bed05904163ce48d10c682f95c9da412')['deltas']['GRPO-Init']
    data['Fallback'] = load(fallback,'72b19a8b0987e2fc5e6344b1a6ea1d80fc8ac29b633df0fc63c154a27a500117')['paired']['RL-agent']
    return data, dict(P6=h, GRPO=digest(grpo), Fallback=digest(fallback))


def tables(data):
    main, ablate, paired, faults, latency, diagnosis = result = [[] for _ in NAMES]
    def add(table, source, population, arm, measure, value):
        require(type(value) in (float,int) and math.isfinite(value), 'invalid table metric')
        table.append((source, population, arm, measure, value))

    for size in SIZES:
        for mode in ('Vanilla','Circular'):
            pop = f'Official test / {size} / {mode}'
            sec = data[1]['results']['test'][size][mode]
            for arm,v in sec['arms'].items():
                add(main,'R1',pop,arm,'accuracy',v['accuracy'])
            for arm,v in sec['paired'].items():
                add(ablate,'R1',pop,arm,'delta pp',v['delta_pp'])
            for arm,v in data[2]['three_seed_means']['test/'+size]['all']['scores'][mode].items():
                add(main,'R2',pop,arm,'accuracy',v['accuracy'])
        for prefix in ('CrossConsensus','CrossConsensus-covered','P5-312'):
            for subset in ('body','screen','pairs','same','opposite'):
                if prefix=='P5-312' and subset in ('same','opposite'):
                    continue
                cohort = prefix+'/'+subset
                sec = data[5]['tables'][cohort][size]
                if prefix=='CrossConsensus' and subset in data[0]['counts']:
                    require(sec['n']==data[0]['counts'][subset], 'R0/R5 denominator')
                for mode in ('Vanilla','Circular'):
                    pop = f'{cohort} / {size} / {mode}'
                    for arm in methods(size,prefix!='CrossConsensus'):
                        v = sec[mode]['arms'][arm]['accuracy']
                        add(paired,'R5',pop,arm,'accuracy',v)
                        if subset in ('body','screen','pairs'):
                            add(main,'R5',pop,arm,'accuracy',v)
                    for arm,v in sec[mode]['paired'].items():
                        add(ablate,'R5',pop,arm,'delta pp',v['delta_pp'])
    for track in ('local','hybrid'):
        for seed in SEEDS:
            for mode,values in data[3]['scores'][seed]['dev/'+track+'/clean'].items():
                add(ablate,'R3',f'dev / {track} / {seed} / {mode}','Evidence-SFT','net questions',values['net'])
        for split,kind in [('test','clean'),*(('dev',k) for k in ('clean','remove','flip','wrong_box'))]:
            sec = data[4][f'{track}/{split}/{kind}/pooled']
            for arm,stats in sec.items():
                for mode in ('Vanilla','Circular'):
                    pop = f'{split} / {track} / {kind} / {mode}'
                    table = main if split=='test' else faults
                    add(table,'R4',pop,arm,'accuracy',stats[mode]/stats['n'])
                    for ref,v in stats['vs'].items():
                        other = ablate if split=='test' else faults
                        add(other,'R4',pop,arm+' minus '+ref,'delta pp',v[mode]['delta_pp'])
                        if split=='test' and arm.startswith('RL-') and ref in ('Hard-Rule','CE-High'):
                            add(diagnosis,'R4',pop,arm+' minus '+ref,'delta pp',v[mode]['delta_pp'])
    for arm, modes in data['P6']['interventions']['results'].items():
        for mode,conditions in modes.items():
            for kind,v in conditions.items():
                add(faults,'P6b',f'dev / {kind} / {mode}',arm,'accuracy',v['acc'])
    for arm in ARMS:
        for metric in ('mean','p50','p90','p95','calls','wall_clock_speedup','accuracy','trials'):
            add(latency,'P6c-v2','dev sample',arm,metric,data[6][arm][metric])
    for arm,v in data['P6']['systems']['arms'].items():
        for metric in ('mean_seconds','p50_seconds','p95_seconds','measured_runs'):
            add(latency,'P6c','historical dev sample',arm,metric,v[metric])
    for name in ('GRPO','Fallback'):
        add(diagnosis,name,'Official test',name+' minus Init','delta pp',data[name]['delta_pp'])
    require(all(result), 'empty paper table')
    return dict(zip(NAMES,result))


def figures(data, folder):
    font = lambda n: ImageFont.truetype('DejaVuSans.ttf',n)
    colors = ('#0072B2','#D55E00','#009E73','#72549B')
    def canvas(title):
        im = Image.new('RGB',(2100,1350),'white')
        d = ImageDraw.Draw(im)
        d.text((120,75),title,font=font(58),fill='#14253B')
        return im,d
    im,d = canvas('Local routing on the measured development sample')
    x0,y0,w,h = 240,1030,1520,700
    xmax = max(data[6][a]['mean'] for a in ARMS)*1.08
    def point(a):
        return (x0+w*data[6][a]['mean']/xmax, y0-h*data[6][a]['accuracy'])
    for i in range(6):
        y = y0-h*i/5
        d.line((x0,y,x0+w,y),fill='#D1D6DC',width=2)
        d.text((x0-90,y-20),f'{20*i}%',font=font(30),fill='black')
        x = x0+w*i/5
        d.text((x-25,y0+16),f'{xmax*i/5:.1f}',font=font(29),fill='black')
    d.text((x0,230),'Accuracy',font=font(35),fill='black')
    d.text((760,1110),'Mean wall time (seconds)',font=font(35),fill='black')
    frontier = []
    for a in sorted(ARMS,key=lambda a:(data[6][a]['mean'],-data[6][a]['accuracy'])):
        if not frontier or point(a)[1]<frontier[-1][1]:
            frontier.append(point(a))
    if len(frontier)>1:
        d.line(frontier,fill='#626D78',width=5)
    for i,a in enumerate(ARMS):
        x,y = point(a)
        d.ellipse((x-15,y-15,x+15,y+15),fill=colors[i])
        d.text((110+510*i,1220),a,font=font(32),fill=colors[i])
    im.save(folder/FIGURES[0],dpi=(300,300))
    im,d = canvas('Dual-frame accuracy and local fault robustness')
    panels = [('CrossConsensus / 4B / Circular',('body','screen','pairs'),('Local CE-High','Local RL-High')),
              ('Official dev / 4B / Circular',('clean','remove','flip','wrong_box'),('CE-High','RL-High'))]
    for j,(title,groups,arms) in enumerate(panels):
        left = 125+1020*j
        d.text((left,230),title,font=font(39),fill='black')
        for k,g in enumerate(groups):
            y = 385+170*k
            d.text((left,y-54),g,font=font(34),fill='black')
            for i,a in enumerate(arms):
                if j==0:
                    v = data[5]['tables']['CrossConsensus/'+g]['4B']['Circular']['arms'][a]['accuracy']
                else:
                    stats = data[4]['local/dev/'+g+'/pooled'][a]
                    v = stats['Circular']/stats['n']
                yy = y+i*49
                d.rectangle((left,yy,left+665*v,yy+30),fill=colors[i])
                d.text((left+680,yy-5),f'{100*v:.2f}%',font=font(29),fill=colors[i])
        for i,a in enumerate(arms):
            d.text((left+i*430,1170),a,font=font(34),fill=colors[i])
    im.save(folder/FIGURES[1],dpi=(300,300))


def latex(text):
    return str(text).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')


def render(folder, data):
    for name,rows in tables(data).items():
        with (folder/(name+'.csv')).open('w',newline='') as out:
            csv.writer(out).writerows([HEAD,*rows])
        with (folder/(name+'.md')).open('w') as md, (folder/(name+'.tex')).open('w') as tex:
            tex.write(r'\begin{longtable}{llllr}'+'\n')
            for i,row in enumerate([HEAD,*rows]):
                md.write('| '+' | '.join(map(str,row))+' |\n')
                tex.write(' & '.join(map(latex,row))+r' \\'+'\n')
                if i==0:
                    md.write('|---|---|---|---|---:|\n')
                    tex.write(r'\hline'+'\n')
            tex.write(r'\end{longtable}'+'\n')
    figures(data,folder)
    (folder/'README.md').write_text('# FrameGuard evaluation tables\n\nUse CSV for analysis, Markdown for review '
        'and LaTeX longtable for typesetting. Accuracy is a fraction. Delta pp is a paired percentage-point '
        'difference. Official splits have historical exposure. P5 labels are machine consensus without independent human verification. '
        'CrossConsensus-covered is the historical subset. Local speedup uses the measured always-call '
        'R2 mean as numerator. Mean and percentiles are seconds per question. Weight transfers between CPU and GPU are timed. Historical P6c used its own dev sample.\n\n'
        +'\n'.join(f'- [{n}]({n}.md)' for n in NAMES)+'\n')


def build(latency, output=OUTPUT, reports=ROOT/'reports'):
    data, hashes = sources(latency,reports)
    require(not output.exists(),'output already exists')
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/'bundle'
        stage.mkdir()
        render(stage,data)
        write(stage/'seal.json',dict(sources=hashes,files={p.name:digest(p) for p in sorted(stage.iterdir())}))
        stage.rename(output)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('latency_run',type=Path)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    return parser.parse_args()


if __name__=='__main__':
    args = arguments()
    build(args.latency_run,args.output)
