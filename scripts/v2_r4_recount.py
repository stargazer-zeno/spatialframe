"""Grade sealed R4 endpoints and independently recount paired hits and source intervals.

Usage: v2_r4_recount.py RUN REPORT. Verify every expected artifact and ID axis before
opening official labels. Write integer counts, source-cluster intervals and Chinese tables.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from v2_r3_build_data import ROOT, SEEDS, checked, digest, read, write

METHODS = ('SFT-Cyclic','Hard-Rule','R3-Pooled-Cyclic','CE-High','CE-Balanced',
           'CE-Budget-Aligned','RL-High','RL-Balanced')
LEGACY = 'R3-Single-Rotation'
TRACKS = ('local','hybrid')


def verified(run):
    seal = read(run/'blind/seal.json')
    protocol = read(checked(run/'protocol.json',seal['protocol']))
    if protocol['seeds']!=list(SEEDS) or list(METHODS)!=protocol['methods']:
        raise ValueError('Wrong method universe')
    for name,h in seal['fits'].items():
        checked(run/name,h)
    axes = {}
    audit = read(ROOT/'reports/paper_p4_scale_9b/audit.json')['public_assets']
    public = ROOT.parent/'native-joint-evidence-v1/artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91'
    for split in ('dev','test'):
        axis = read(checked(public/(split+'.json'),audit[split]['public']))
        axes[split] = [(r['id'],r['source_group'],len(r['options'])) for r in axis]
    banks = {}
    expected = set()
    for track in TRACKS:
        for split,n in [('dev',556),('test',1107)]:
            for kind in ('clean','remove','flip','wrong_box') if split=='dev' else ('clean',):
                stack = []
                for seed in SEEDS:
                    name = f'blind/{track}/{seed}/{split}_{kind}.jsonl'
                    expected.add(name)
                    rows = [json.loads(line) for line in checked(run/name,seal['files'][name]).read_bytes().splitlines()]
                    if len(rows)!=n or len({r['id'] for r in rows})!=n:
                        raise ValueError('Incomplete axis')
                    if [(r['id'],r['group'],r['n']) for r in rows]!=axes[split]:
                        raise ValueError('Unbound official public axis')
                    for r in rows:
                        if (r['track'],r['split'],r['condition'],r['seed'])!=(track,split,kind,seed):
                            raise ValueError('Mixed evaluation axes')
                        if set(r['predictions'])!=set(METHODS) or set(r['calls'])!=set(METHODS):
                            raise ValueError('Incomplete endpoints')
                        for m,v in r['predictions'].items():
                            if len(v)!=r['n'] or len(set(v))!=1 or not 0<=v[0]<r['n']:
                                raise ValueError('Invalid cyclic endpoint')
                            if m.startswith(('CE-','RL-')):
                                if not r['calls'][m] and v!=r['predictions']['SFT-Cyclic']:
                                    raise ValueError('Skip changed raw decision')
                                if r['calls'][m] and r['guard'] and v[0]!=r['geo']:
                                    raise ValueError('Broken consensus guard')
                    stack.extend(rows)
                banks[track,split,kind] = stack
    if expected!=set(seal['files']):
        raise ValueError('Unexpected sealed file universe')
    return banks


def labels(split):
    base = ROOT/'data/annotations/native_official_v3'
    name = ('val' if split=='dev' else 'test')+'_gold.jsonl'
    path = checked(base/name,read(base/'manifest.json')['outputs'][name])
    return {r['id']:'ABCD'.index(r['answer']) for r in map(json.loads,path.read_bytes().splitlines())}


def endpoint(r,m):
    return r['legacy'] if m==LEGACY else r['predictions'][m]


def analyze(rows,gold):
    groups,ix = np.unique([r['group'] for r in rows],return_inverse=True)
    y = np.array([gold[r['id']] for r in rows])
    rng = np.random.default_rng(20260920)
    draw = rng.integers(len(groups),size=(2000,len(groups)))
    denom = np.bincount(ix)[draw].sum(1)
    result = {}
    hits = {}
    for m in (*METHODS,LEGACY):
        v = [endpoint(r,m) for r in rows]
        hits[m] = np.array([np.array([a[0]==t,all(x==t for x in a)]) for a,t in zip(v,y)])
    for m in METHODS:
        refs = ['SFT-Cyclic','Hard-Rule']
        if m.startswith('RL'):
            refs += [m.replace('RL','CE'),'CE-Budget-Aligned','R3-Pooled-Cyclic']
        if m=='R3-Pooled-Cyclic':
            refs += [LEGACY]
        calls = sum(r['calls'][m] for r in rows)
        outcome = dict(n=len(rows),calls=calls,Vanilla=int(hits[m][:,0].sum()),
                       Circular=int(hits[m][:,1].sum()),vs={})
        for ref in dict.fromkeys(refs):
            measures = {}
            for col,label in enumerate(('Vanilla','Circular')):
                d = hits[m][:,col].astype(int)-hits[ref][:,col]
                grouped = np.bincount(ix,weights=d)
                ci = np.quantile(100*grouped[draw].sum(1)/denom,[.025,.975]).tolist()
                fixed,harmed = int(sum(d>0)),int(sum(d<0))
                # Separate scalar recount uses all rotations and the public row-label join.
                def correct(v,t):
                    return t==v[0] if col==0 else set(v)=={t}
                pairs = [(correct(endpoint(r,m),gold[r['id']]),correct(endpoint(r,ref),gold[r['id']])) for r in rows]
                if (sum(a for a,b in pairs),sum(a and not b for a,b in pairs),sum(b and not a for a,b in pairs))!=(
                        outcome[label],fixed,harmed):
                    raise ValueError('Independent integer recount mismatch')
                measures[label]=dict(fixed=fixed,harmed=harmed,delta_pp=100*(fixed-harmed)/len(rows),ci95_pp=ci)
            outcome['vs'][ref] = measures
        result[m] = outcome
    return result



def audit_oof(run):
    from v2_r1_evaluate import PUBLIC
    from v2_r3_build_data import semantic
    protocol = read(run/'protocol.json')
    base = ROOT/'data/annotations/native_final_review_v2'
    labels_train = {r['id']:ord(r['answer'])-65 for r in map(json.loads,checked(
        base/'train_gold.jsonl',protocol['train_gold_sha256']).read_bytes().splitlines())}
    frozen = {r['id']:r['fold'] for r in read(checked(ROOT/'reports/v2_r0_readiness/train_5fold.json',
                                                         protocol['folds_sha256']))}
    assets = read(ROOT/'reports/paper_p4_scale_9b/audit.json')['public_assets']['train']
    items = read(checked(PUBLIC/'train.json',assets['public']))
    training = read(ROOT/'reports/paper_p2_dual_stream/audit.json')
    summary = {}
    for seed in SEEDS:
        name = f'prior_{seed}.json'
        priors = read(checked(Path(training['run'])/name,training['public_inputs'][name]))
        raw,ys = [],[]
        for it,prior in zip(items,priors,strict=True):
            if it['id']!=prior['id']:
                raise ValueError('OOF prior axis mismatch')
            opts = list(map(semantic,it['options']))
            order = sorted(range(len(opts)),key=opts.__getitem__)
            z = np.asarray(prior['raw_scores'])
            p = np.exp(z-z.max(1,keepdims=True))
            p /= p.sum(1,keepdims=True)
            avg = np.mean([np.roll(v,i) for i,v in enumerate(p)],0)[order]
            raw.append(np.flatnonzero(avg.max()-avg<=1e-12)[0])
            ys.append(order.index(labels_train[it['id']]))
        for track in TRACKS:
            entry = read(run/f'oof_{track}_{seed}.json')
            ids = [it['id'] for it in items]
            if ids!=entry['ids'] or len(set(entry['faults']))!=561 or entry['fold']!=[frozen[k] for k in ids+entry['faults']]:
                raise ValueError('OOF exposure differs from frozen folds')
            for name,point in entry['picks'].items():
                out = entry['outputs'][name.split('-')[0]][str(point['cost'])]
                calls = np.asarray(out['prob'])>=point['cut']
                hits = int(sum(np.where(calls,out['post'],raw)==ys))
                if (int(calls.sum()),hits)!=(point['calls'],point['hits']):
                    raise ValueError('OOF cutoff replay failed')
            summary[f'{track}/{seed}'] = entry['picks']
    return summary


def grade(run,report):
    banks = verified(run)
    oof = audit_oof(run)
    # Both official files stay closed until all track/seed/condition hashes pass.
    gold = {s:labels(s) for s in ('dev','test')}
    from v2_r3_build_data import public_r2
    boundary = {}
    for split in ('dev','test'):
        observations,_ = public_r2(split)
        boundary[split] = {r['id'] for r in observations if r['scores'] and max(r['scores'])<3}
    metrics = {}
    for (track,split,kind),rows in banks.items():
        if set(gold[split])!={r['id'] for r in rows}:
            raise ValueError('Official label axis mismatch')
        units = {str(seed):[r for r in rows if r['seed']==seed] for seed in SEEDS}
        units['pooled'] = rows
        for sub,fn in [('fallback',lambda r:r['fallback']),('animal4',lambda r:r['n']==4),
                       ('guard',lambda r:r['guard']),('exposed',lambda r:r['applied'])]:
            vals = [r for r in rows if fn(r)]
            if vals:
                units['pooled_'+sub] = vals
        if track=='local' and kind=='clean':
            subset = [r for r in rows if r['id'] in boundary[split]]
            if subset:
                units['pooled_low_candidate'] = subset
        for unit,subset in units.items():
            metrics['/'.join((track,split,kind,unit))]=analyze(subset,gold[split])
    report.mkdir(parents=True,exist_ok=True)
    write(report/'metrics.json',metrics)
    write(report/'independent_recount.json',dict(seal_sha256=digest(run/'blind/seal.json'),
          metrics_sha256=digest(report/'metrics.json'),source_group_draws=2000,seed=20260920,
          verified_files=len(read(run/'blind/seal.json')['files']),verified_tables=len(metrics),
          checked='independent scalar correct/fixed/harmed vs vector count for each comparison, both readouts',
          working_points=oof,guard_call_violations=0,skip_violations=0))
    for a,b in [('blind/seal.json','seal.json'),('protocol.json','protocol.json')]:
        shutil.copyfile(run/a,report/b)
    report_text(report,metrics,run)


def report_text(report,metrics,run):
    text = ['# R4 几何守门策略训练与盲评','',
            '本报告用于核对三种子全分母盲评。metrics.json 按轨道、划分、干预和种子列出正确数、调用数、净纠错及来源配对区间。',
            '',f'运行目录 `{run}`。冻结 4B 上游与三份 R3 权重，CPU 回放，新增外部 API 调用为 0。',
            '训练使用 R0 五折、2,247 道清洁题及每种子每轨 561 个额外故障视图。两臂共享初始化、曝光顺序、训练步数和守门掩码。仅仲裁器折外，R3 已见训练图像。',
            'R3 独立池化基线取 T=1，策略输入取 T=2.5。按每行 softmax、原选项轴对齐、等权平均。并列时按公开选项文本定序。两臂的连续候选分数、几何、视觉特征相同。',
            '共识守门约束被调用的终答头。跳过工具时保留原图预测，因此高精度与平衡点均可能在仅 R3 支持正确几何的题上损失精度。',
            '清洁硬规则逐题核对 R1/R2。Hybrid dev 错框使用 P6b 干预与对应标记前向，Local 错框使用 R3 的本地不相交候选；缺少对应错框标记读出时退回原图。两轨错框暴露集合不同。',
            '所有调用率均为缓存回放的策略决策。未测量实际端到端延迟。历史划分已有暴露。',
            '', '## 三种子全分母结果','',
            '每格为正确率 / 调用率（%）。各封存方法 Vanilla 与 Circular 相等。三种子共用同一批来源重采样。','',
            '|轨道 / 划分 / 干预|'+'|'.join(METHODS)+'|','|---|'+'---:|'*len(METHODS)]
    for k,row in metrics.items():
        if k.endswith('/pooled'):
            text.append('|'+k[:-7]+'|'+'|'.join(f"{100*v['Circular']/v['n']:.2f} / {100*v['calls']/v['n']:.1f}" for v in row.values())+'|')
    text += ['','## 清洁测试集的配对差异','',
             '|轨道|工作点|对照|错→对|对→错|差值 pp [95% CI]|','|---|---|---|---:|---:|---|']
    for track in TRACKS:
        table = metrics[f'{track}/test/clean/pooled']
        for m in ('RL-High','RL-Balanced','R3-Pooled-Cyclic'):
            for ref,v in table[m]['vs'].items():
                c = v['Circular']
                text.append(f"|{track}|{m}|{ref}|{c['fixed']}|{c['harmed']}|{c['delta_pp']:+.2f} [{c['ci95_pp'][0]:+.2f}, {c['ci95_pp'][1]:+.2f}]|")
    text += ['','## 几何缺失、边界候选与共识子集','',
             '清洁 test 三种子合并。转换均相对对应轨道硬规则，包含 Skip。调用后的共识锁定在两轨、所有故障条件下均逐条核对。','',
             '|轨道|子集|种子×题数|RL 高准正确率|错→对|对→错|净变化 pp [95% CI]|','|---|---|---:|---:|---:|---:|---|']
    for track in TRACKS:
        for sub in ('fallback','animal4','guard','low_candidate'):
            key = f'{track}/test/clean/pooled_{sub}'
            if key in metrics:
                a = metrics[key]['RL-High']
                d = a['vs']['Hard-Rule']['Circular']
                lo,hi = d['ci95_pp']
                text.append(f"|{track}|{sub}|{a['n']}|{100*a['Circular']/a['n']:.2f}%|{d['fixed']}|{d['harmed']}|{d['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]|")
    text += ['','## 五折选点与实际预算','',
             '下表按训练折外预测冻结阈值。每格为训练 OOF 调用率 / 清洁 test 调用率（%）。预算对齐以训练 OOF 为准。','',
             '|轨道|种子|CE 高准|CE 平衡|CE 对齐|RL 高准|RL 平衡|','|---|---:|---:|---:|---:|---:|---:|']
    for track in TRACKS:
        for seed in SEEDS:
            picks = read(run/f'oof_{track}_{seed}.json')['picks']
            test = metrics[f'{track}/test/clean/{seed}']
            rates = [f"{100*picks[m]['calls']/2247:.1f} / {100*test[m]['calls']/test[m]['n']:.1f}" for m in METHODS[3:]]
            text.append(f'|{track}|{seed}|'+'|'.join(rates)+'|')
    text += ['','## 结果解读','']
    for track in TRACKS:
        tab = metrics[f'{track}/test/clean/pooled']
        v = tab['RL-High']['vs']['Hard-Rule']['Circular']
        w = tab['RL-High']['vs']['CE-High']['Circular']
        text.append(f"清洁 test（{track}）上，RL 高准比硬规则 {v['delta_pp']:+.2f} pp，比同预算训练的 CE 高准 {w['delta_pp']:+.2f} pp。")
        for fault in ('flip','wrong_box'):
            t = metrics[f'{track}/dev/{fault}/pooled']['RL-High']['vs']['Hard-Rule']['Circular']
            lo,hi = t['ci95_pp']
            text.append(f"dev {fault} 上相对硬规则 {t['delta_pp']:+.2f} pp，95% CI [{lo:+.2f}, {hi:+.2f}]。")
    text += ['','置信区间跨 0 的比较无法确认优势。完整三种子逐项数据及 fallback、animal4、守门、暴露子集见 metrics.json。独立复算核对所有整数表。']
    (report/'README.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    cli.add_argument('report',type=Path)
    args = cli.parse_args()
    grade(args.run,args.report)
