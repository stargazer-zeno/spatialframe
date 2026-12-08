"""Generate the P4 Chinese scale report, resource ledger and 300 dpi figures.

Usage: RUN REPORT. Reads audited P4 statistics and archived 4B training and
raw-reader timings; distinct timing protocols and missing historical totals
are explicitly identified in the report.
"""
import gzip
import json
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont
from paper_p4_metrics import CORE,PAIRS,SEEDS,read,save,digest


def resources(run,out):
    cfg=read(run/'protocol.json');old=Path(cfg['upstream'])
    ledger={}
    for label,root in [('4B',old),('9B',run)]:
        sft=[]
        for seed in SEEDS:
            s=root/str(seed);cost=read(s/'resource.json')
            step=json.loads((s/'steps.jsonl').read_text().splitlines()[-1])
            sft.append(dict(seed=seed,training_s=step['seconds'],wall_s=cost.get('wall_seconds',cost.get('worker_wall_seconds')),
                allocated=cost.get('allocated',cost.get('torch_peak_allocated_bytes')),
                reserved=cost.get('reserved',cost.get('torch_peak_reserved_bytes'))))
        ledger[label]=dict(sft=sft)
    metrics=read(out/'audit.json')['forward']
    totals={k:sum(v[k] for splits in metrics.values() for v in splits.values()) for k in ('tokens','gpu_ms','physical','wall_seconds')}
    totals['peak_allocated']=max(v['peak_allocated'] for splits in metrics.values() for v in splits.values())
    ledger['9B']['all_forward']=totals
    prior=Path('reports/paper_p2_dual_stream/questions.jsonl.gz')
    assert digest(prior)==read(prior.parent/'audit.json')['outputs'][prior.name]
    with gzip.open(prior,'rt') as f:costs=[json.loads(line)['cost']['original'] for line in f]
    ledger['4B']['train_raw']=dict(tokens=sum(v['visual_tokens'] for v in costs),gpu_ms=sum(v['gpu_ms'] for v in costs),
                                    peak_allocated=max(v['peak_allocated_bytes'] for v in costs))
    nine=dict(tokens=0,gpu_ms=0,peak_allocated=0)
    for seed in SEEDS:
        path=Path(metrics[str(seed)]['train']['rows'])
        with path.open() as f:
            for line in f:
                for v in json.loads(line)['cost']['raw']:
                    nine['tokens']+=v['tokens'];nine['gpu_ms']+=v['gpu_ms']
                    nine['peak_allocated']=max(nine['peak_allocated'],v['peak_allocated'])
    ledger['9B']['train_raw']=nine
    save(out/'resources.json',ledger)
    return ledger


def figures(out,m,cfg):
    fontdir=Path('/usr/share/fonts/truetype/dejavu')
    def font(size,b=False):
        return ImageFont.truetype(str(fontdir/('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')),size)
    for kind in ('scale','pareto'):
        im=Image.new('RGB',(2700,1210),'white');d=ImageDraw.Draw(im)
        def label(x,y,s,size=28,color='#293b41',anchor='la',bold=False):
            d.text((x,y),s,font=font(size,bold),fill=color,anchor=anchor)
        label(80,42,'Core accuracy across backbone scales' if kind=='scale' else 'Qwen3.5-9B routing: accuracy and tool use',52,bold=True)
        label(82,117,'Three frozen SFT seeds   /   Original-order accuracy   /   Bars: source-paired 95% intervals for 9B',29)
        for j,split in enumerate(('dev','test')):
            v=m[split];x0=150+j*1330;x1=x0+1110;y0=930;y1=245
            label(x0,170,'Development  /  556 questions' if split=='dev' else 'Historical test  /  1,107 questions',36,bold=True)
            low=.3;high=1.
            yp=lambda x:y0-(x-low)/(high-low)*(y0-y1)
            for q in range(30,101,10):
                y=yp(q/100);d.line((x0,y,x1,y),fill='#dce2e3',width=2);label(x0-16,y,f'{q}%',25,anchor='rm')
            d.line((x0,y1,x0,y0,x1,y0),fill='#354349',width=3)
            if kind=='scale':
                labels=['Zero-shot','Single','Cyclic','RO','R-Marked','Init','All-call']
                for h,(scale,color) in enumerate([('4B','#6079ac'),('9B','#087c71')]):
                    pts=[]
                    for i,arm in enumerate(CORE):
                        xx=x0+(i+.5)*(x1-x0)/7+(-7 if h==0 else 7)
                        stat=(v['four_b'] if h==0 else v['arms'])[arm]['vanilla'];y=yp(stat['mean'])
                        pts.append((xx,y));d.ellipse((xx-7,y-7,xx+7,y+7),fill=color)
                        if h:
                            l,u=stat['ci95'];d.line((xx,yp(l),xx,yp(u)),fill=color,width=3)
                            label(xx-7,y0+22,labels[i],23,anchor='ma')
                    d.line(pts,fill=color,width=4)
            else:
                for arm,color in [('CE-budget','#a15f95'),('Margin','#6483ad'),('Entropy','#cc812d'),('RL','#087c71')]:
                    rows=sorted((t['call']['mean'],t['vanilla']['mean']) for name,t in v['arms'].items() if name.startswith(arm+':'))
                    pts=[];best=-1
                    for q,a in rows:
                        xx=x0+(x1-x0)*q;y=yp(a);d.ellipse((xx-3,y-3,xx+3,y+3),fill=color)
                        if a>best:pts.append((xx,y));best=a
                    if len(pts)>1:d.line(pts,fill=color,width=4)
                for i,(name,key) in enumerate(cfg['routing']['picks'].items()):
                    point=v['arms'][key];xx=x0+(x1-x0)*point['call']['mean'];y=yp(point['vanilla']['mean'])
                    l,u=point['vanilla']['ci95'];d.line((xx,yp(l),xx,yp(u)),fill='#075f58',width=4)
                    d.ellipse((xx-9,y-9,xx+9,y+9),fill='white',outline='#08665d',width=4)
                    label(xx+13,yp(l)+4 if i==0 else yp(u)-38,'B' if i==0 else 'H',25,bold=True)
                for i in range(6):label(x0+(x1-x0)*i/5,y0+22,f'{i*20}%',27,anchor='ma')
                label((x0+x1)/2,y0+70,'Tool call rate',30,anchor='ma')
        legend=[('4B','#6079ac'),('9B','#087c71')] if kind=='scale' else [('RL route','#087c71'),('Entropy','#cc812d'),('Margin','#6483ad'),('CE budget sweep','#a15f95')]
        for i,(text,color) in enumerate(legend):
            x=120+i*570;d.line((x,1115,x+60,1115),fill=color,width=5);label(x+75,1115,text,30,anchor='lm')
        im.save(out/('scale_comparison.png' if kind=='scale' else 'pareto_9b.png'),dpi=(300,300))


def report(run,out):
    m=read(out/'metrics.json');cfg=read(out/'protocol.json');res=resources(run,out)
    figures(out,m,cfg)
    lines=['# P4：Qwen3.5-9B 规模复现','',
        '用途：在相同训练问题、工具观察和评分规则下，核验显式几何增益及成本感知路由在 9B 骨干上的可迁移性。官方历史 test 曾用于本项目开发。','',
        '## 核心链路','','各单元为三种子平均 Vanilla / Circular。9B 零样本与 Gemini 严格原序/循环直接重新解析 P1 原始回执。9B 自身门控及 P3a 只在训练集拟合，两个划分的盲预测都封存后才读取金标。','',
        '| 方法 | dev 4B | dev 9B | test 4B | test 9B |','|---|---:|---:|---:|---:|']
    for arm in CORE+('Gemini',):
        cells=[]
        for data in m.values():
            for src in ('four_b','arms'):
                v=data[src][arm]
                cells.append(f"{v['vanilla']['mean']:.2%} / {v['circular']['mean']:.2%}")
        lines.append('| '+arm+' | '+' | '.join(cells)+' |')
    lines+=['','## 链路增量与跨规模差异','','按相同来源簇联合重采样 2,000 次（种子 20260920），各种子的题目和动作始终配对。下表给出指定主指标，完整双指标及 9B − 4B 的增量差区间在 metrics.json。','',
        '| 划分 | 增量 | 指标 | 4B pp | 9B pp [95% CI] | 9B 错→对 / 对→错（三种子合计） |','|---|---|---|---:|---:|---:|']
    for split,data in m.items():
        for a,b in PAIRS:
            k=b+' minus '+a;metric='circular' if (a,b)==('SFT-Single','SFT-Cyclic') else 'vanilla'
            nine=data['pairs'][k][metric];old=data['scale'].get(k,{}).get(metric)
            four=f"{100*old['four']['mean']:+.2f}" if old else '—'
            lo,hi=nine['ci95']
            lines.append(f"| {split} | {b} − {a} | {metric} | {four} | {100*nine['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {sum(nine['fixed']):g} / {sum(nine['harmed']):g} |")
    lines+=['','## 9B P3a 路由','','复用 P3a 的调用前词法与原图特征、邻居数候选、代价网格、五折来源留出和工作点规则。Random 使用 128 次预算匹配伯努利采样，完整阈值及 CE 对照见结构化结果。','',
        '| 划分 | 方法 | λ | 调用率 | Vanilla / Circular | 原序逐种子答对 |','|---|---|---:|---:|---:|---|']
    for split,data in m.items():
        for name,key in [*( (k,k) for k in ('Always-Skip','Always-Call','Init','Init-4B-policy')),*cfg['routing']['picks'].items(),
                         *((k,k) for k in ['Random-matched:'+l for l in cfg['routing']['picks']])]:
            t=data['arms'][key];lam=key[3:] if key.startswith('RL:') else '—'
            lines.append(f"| {split} | {name} | {lam} | {t['call']['mean']:.2%} | {t['vanilla']['mean']:.2%} / {t['circular']['mean']:.2%} | "+' / '.join(f'{x:g}' for x in t['vanilla']['counts'])+' |')
    curves=read(run/'heads/oof.json')
    lines+=['','下表按训练 OOF 的调用率为每个代表点选取最接近的阈值网格点，CE 同 λ 另列。运行时调用率可随划分变化。','',
            '| 划分 | 9B 工作点 | 对照 | 实际调用率 | Vanilla / Circular |','|---|---|---|---:|---:|']
    for split,data in m.items():
        for label,pick in cfg['routing']['picks'].items():
            rates=lambda name:sum(v['rate'] for v in curves[name])/3
            matched=[min((n for n in curves if n.startswith(prefix+':')),key=lambda n:abs(rates(n)-rates(pick))) for prefix in ('Entropy','Margin','CE-budget')]
            for k in ['CE'+pick[2:],*matched]:
                v=data['arms'][k]
                lines.append(f"| {split} | {label} | {k} | {v['call']['mean']:.2%} | {v['vanilla']['mean']:.2%} / {v['circular']['mean']:.2%} |")
    lines+=['','## 资源与偏离登记','','SFT 时间取各步训练累计时长。表中原图推理同为 2,247 训练题、三份适配器、全部循环排列；4B 采用 P2 原图合批计时，9B 保留 4B 原始核心链路的单排列前向方式。两列时间与显存包含批处理方式差异。','',
        '| 骨干 | 正式 SFT 总 GPU 小时 | 训练峰值 allocated / reserved GiB | train 原图视觉 token | train 原图 GPU 小时 | train 原图推理峰值 GiB |','|---|---:|---:|---:|---:|---:|']
    for scale,v in res.items():
        s=v['sft'];raw=v['train_raw']
        lines.append(f"| {scale} | {sum(r['training_s'] for r in s)/3600:.3f} | {max(r['allocated'] for r in s)/2**30:.2f} / {max(r['reserved'] for r in s)/2**30:.2f} | {raw['tokens']:,} | {raw['gpu_ms']/3600000:.3f} | {raw['peak_allocated']/2**30:.2f} |")
    v=res['9B']['all_forward']
    lines+=['',f"9B 全部划分的三视图共 {v['physical']:,} 次物理前向、{v['tokens']:,} 个视觉 token、{v['gpu_ms']/3600000:.3f} GPU 小时（CUDA 事件），前向峰值分配 {v['peak_allocated']/2**30:.2f} GiB。4B 历史实验没有同覆盖的全量无标记训练裁剪计时。没有标记观察时回退原图，整图等价裁剪复用相同原图分数。",'',
        '按授权范围只使用 9B，跳过 P2 双流、7B 与 P5/P6。所有 DINO/RTMW/足端及图像观察均来自封存，商业 API 调用为零。梯度检查点沿用 4B 原始设置。8 题冒烟在原适配器和重载适配器上逐项复现 logits，显存及每步损失见 protocol.json。','',
        '## 实验解读','']
    for split,data in m.items():
        delta=data['scale']['Init minus R-Marked']['vanilla'];nine=delta['nine'];four=delta['four']
        diff=delta['difference_in_differences'];lo,hi=diff['ci95']
        lines.append(f"- {split} 显式几何在 9B 上新增 {sum(nine['fixed']):g} 次纠错、引入 {sum(nine['harmed']):g} 次致错。平均净增 {100*nine['mean']:+.2f} pp，4B 为 {100*four['mean']:+.2f} pp。配对的增量差为 {100*diff['mean']:+.2f} pp，95% CI [{100*lo:+.2f}, {100*hi:+.2f}]。")
        for family,count in sorted(data['families'].items()):
            a=data['arms']['Init']['vanilla']['families'][family]
            b=data['arms']['R-Marked']['vanilla']['families'][family]
            lines.append(f"  - {family}（{count} 题）：9B 的几何增益为 {100*(sum(a)-sum(b))/3:+.2f} pp。")
        transfer=data['pairs']['Init minus Init-4B-policy']['vanilla']
        lines.append(f"- {split} 重新拟合 9B 门控相对直接迁移 4B 门控的净变化为 {100*transfer['mean']:+.2f} pp。")
    lines+=['','[跨规模图](scale_comparison.png) · [9B 路由图](pareto_9b.png) · [全量分支、分题型指标](metrics.json) · [逐题结果](questions.jsonl.gz) · [资源](resources.json) · [协议](protocol.json) · [指纹及原始运行路径](audit.json) · [独立复算](independent_recount.json)','']
    (out/'README.md').write_text('\n'.join(lines))


if __name__=='__main__':report(Path(sys.argv[1]),Path(sys.argv[2]))
