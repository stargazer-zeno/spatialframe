"""Recompute R3 integer transitions from sealed per-order logits. Usage: RUN.

Checks every per-seed and pooled numerator and fitted threshold independently
against the primary metrics, using original gold and historical hard-rule rows.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from v2_r3_build_data import ROOT, SEEDS, R2, checked, digest, read, write


def rows(path):
    with path.open() as stream:
        return list(map(json.loads,stream))


def outcomes(z,y):
    # Compare gold's displayed slot to the stable descending score order.
    wins = [sorted(range(len(v)),key=lambda j:-v[j])[0]==(y-i)%len(v) for i,v in enumerate(z)]
    return [wins[0],all(wins)]


def hit(pred,y):
    return [pred[0]==y,set(pred)=={y}]


def recount(run):
    metrics = read(run/'metrics.json')
    seal = run/'blind/seal.json'
    checked(seal,metrics['blind_sha256'])
    for path,fingerprint in read(seal).items():
        checked(run/path,fingerprint)
    bank = {r['id']:r for r in read(run/'train_public.json')}
    labels = {}
    for split,name in [('train','native_final_review_v2/train_gold.jsonl'),('dev','native_official_v3/val_gold.jsonl')]:
        p = ROOT/'data/annotations'/name
        labels[split] = {r['id']:ord(r['answer'])-65 for r in rows(checked(p,read(p.parent/'manifest.json')['outputs'][p.name]))}
    counts = defaultdict(lambda:[0]*5)
    def tally(seed,name,a,b):
        for s in (seed,'three_seed_pooled'):
            for metric,new,old in zip(('Vanilla','Circular'),a,b):
                c = counts[s,name,metric]
                for i,inc in enumerate((1,new,old,new and not old,old and not new)):
                    c[i] += int(inc)
    p2 = read(ROOT/'reports/paper_p2_dual_stream/audit.json')
    p6 = Path(read(ROOT/'reports/paper_p6_mechanisms/audit.json')['source_run'])/'intervene/blind'
    for seed in map(str,SEEDS):
        prior = f'prior_{seed}.json'
        old = {r['id']:r['init'] for r in read(checked(Path(p2['run'])/prior,p2['public_inputs'][prior]))}
        dev = {r['id']:r['predictions'] for r in read(checked(p6/(seed+'.json'),read(p6/'seal.json')[seed]))}
        path = f'blind/4B/{seed}/dev/rows.jsonl'
        local = {r['id']:r['predictions'] for r in rows(checked(R2/path,read(ROOT/'reports/v2_r2_local_stack/seal.json')[path]))}
        for split in labels:
            for mode in ('local','hybrid'):
                hard = []
                for r in rows(run/'blind'/seed/(split+'.jsonl')):
                    key = r['id']
                    y = labels[split][key]
                    z = r['scores']
                    a = outcomes(z[mode+'/clean'],y)
                    d = outcomes(z['direct'],y)
                    if split=='dev':
                        tally(seed,'dev/'+mode+'/clean',a,hit(local[key] if mode=='local' else dev[key]['clean']['agent'],y))
                        tally(seed,'dev/'+mode+'/remove',outcomes(z[mode+'/remove'],y),hit(dev[key]['remove']['agent'],y))
                    else:
                        item = bank[key]
                        fallback = item['local']['proposed']=='none' if mode=='local' else item['called_fallback'][seed]
                        if fallback or item['family']=='animal4':
                            first,second = sorted(z['direct'][0],reverse=True)[:2]
                            hard.append((item['fold'],first-second,a,d,hit(old[key],y)))
                    for kind in ('flip','wrong_box'):
                        arm = mode+'/'+kind
                        proposal = r['proposals'][arm]
                        ref = d if proposal=='none' else [r['options'][y]==proposal]*2
                        if split=='dev' and mode=='hybrid':
                            ref = hit(dev[key]['wrong' if kind=='wrong_box' else kind]['agent'],y)
                        changed = outcomes(z[arm],y)
                        tally(seed,split+'/'+arm,changed,ref)
                        if r['applied'][arm]:
                            tally(seed,split+'/'+arm+'/exposed',changed,ref)
                if split=='train':
                    for fold in range(5):
                        trials = []
                        for cutoff in (-1,0,.5,1,2,4,1e6):
                            selected = [v for v in hard if v[0]!=fold and v[1]<=cutoff]
                            trials.append((-sum(v[2][1]-v[3][1] for v in selected),len(selected),cutoff))
                        best = min(trials)[2]
                        if best!=metrics['gate_cutoffs'][f'{seed}/{mode}/{fold}']:
                            raise ValueError('OOF policy mismatch')
                        for f,margin,clean,direct,init in hard:
                            if f==fold:
                                choice = clean if margin<=best else direct
                                for arm,ref in [('init',init),('direct',direct)]:
                                    tally(seed,f'train/{mode}/hard_oof_vs_'+arm,choice,ref)
    n = 0
    for seed,arms in metrics['scores'].items():
        for arm,record in arms.items():
            for metric,v in record.items():
                fields = ('n','hits','reference_hits','wrong_to_right','right_to_wrong')
                if [v[k] for k in fields]!=counts[seed,arm,metric] or v['net']!=v['hits']-v['reference_hits']:
                    raise ValueError((seed,arm,metric))
                n += 1
    write(run/'independent_recount.json',dict(blind_sha256=digest(seal),metrics_sha256=digest(run/'metrics.json'),
        verified_integer_tables=n,verified_oof_fits=30,agreement=True))


def publish(run):
    """Publish verified receipts and render the compact result table."""
    import shutil
    report = ROOT/'reports/v2_r3_evidence_sft'
    result = read(run/'metrics.json')
    proof = read(run/'independent_recount.json')
    if proof['metrics_sha256']!=digest(run/'metrics.json') or not proof['agreement']:
        raise ValueError('Independent receipt mismatch')
    for dest,source in [('metrics.json','metrics.json'),('independent_recount.json','independent_recount.json'),
                        ('seal.json','blind/seal.json')]:
        shutil.copyfile(run/source,report/dest)
    lines = ['# R3 双流证据微调及训练门禁','',
        '用途：复核三种子训练、双轨循环前向、五折门禁及开发集抗噪结果。','',
        f"门禁判定 **{result['decision']}**。五折留出仅针对门控拟合，SFT 已见全部训练题。开发集和测试集有历史暴露，测试集本阶段仅封存特征。",'',
        f"NAS 运行目录 `{run}`。盲封存 SHA-256 为 `{proof['blind_sha256']}`。训练审计见该目录下的 training_audit.json。",'',
        '| 设置 | 三种子题次 | Circular 命中（准确率） | 参照命中（准确率） | 错→对 | 对→错 | 净变化 pp（95% 来源配对区间） |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,table in sorted(result['scores']['three_seed_pooled'].items()):
        v = table['Circular']
        lo,hi = v['delta_ci95']
        lines.append(f"| {arm} | {v['n']} | {v['hits']}（{100*v['hits']/v['n']:.2f}%） | {v['reference_hits']}（{100*v['reference_hits']/v['n']:.2f}%） | {v['wrong_to_right']} | {v['right_to_wrong']} | {100*v['net']/v['n']:.2f} [{100*lo:.2f}, {100*hi:.2f}] |")
    lines.extend(['','旧 P2 困难样本策略报告每种子平均净变化 −3.67 题。当前门控按冻结训练折拟合，分别列出相对 Init 和当前原图的净变化。旧 P6b Hybrid 硬规则 flip / wrong 分别为 33.21% / 43.47%；开发集 Hybrid 使用同题同种子历史预测配对。Local clean 配对 R2，Local 故障配对受扰语义硬采纳，缺少提议则使用原图。','',
        'exposed 仅计可实际施加扰动的子集。无可用错框的样本在全分母复用清洁读出。remove 与单图原始输入相同。每种子、Vanilla 与 Circular 的全部整数、转移及区间见 metrics.json。','',
        '训练语料清单、计分定义与像素预算见 protocol.json。运行命令依次为 build_data、train、forward_and_gate.py grade、recount.py；前两条入口为 v2_r3_build_data.py 与 v2_r3_train.py，均传入同一运行目录。'])
    (report/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    run = Path(sys.argv[1]).resolve()
    recount(run)
    publish(run)
