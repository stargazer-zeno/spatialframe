"""Publish P3a Pareto figures and the Chinese evaluation report. Usage: REPORT.

Reads frozen working points, audited split metrics, bootstrap bounds and matched
comparisons. Produces two 300-dpi PNGs and a report that distinguishes observed
cost components from projections for newly requested and historical test items.
"""
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont
from paper_p1_evidence import read


COLORS={'RL':'#175157','CE-budget':'#925ba0','Entropy':'#e08533','Margin':'#4b76b4','CE':'#835c45'}
LABELS={'RL':'RL route','CE-budget':'CE (budget sweep)','Entropy':'Entropy threshold','Margin':'Margin threshold','CE':'CE (same cost)'}
FONT=Path('/usr/share/fonts/truetype/dejavu')


def figure(out,metrics,protocol,fronts,axis):
    im=Image.new('RGB',(2640,1320),'white');d=ImageDraw.Draw(im)
    def font(size,b=False):return ImageFont.truetype(str(FONT/('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')),size)
    def txt(x,y,s,size=31,fill='#243439',anchor='la',bold=False):
        d.text((x,y),s,font=font(size,bold),fill=fill,anchor=anchor)
    txt(100,58,'Accuracy and '+('tool use' if axis=='call_rate' else 'hybrid inference time'),55,bold=True)
    txt(102,146,'Frozen two-action routing   /   Mean over three SFT seeds   /   Bars: source-paired 95% intervals at selected RL points',30)
    for j,split in enumerate(('dev','test')):
        t=metrics[split];x0=160+j*1290;x1=x0+1090;y0=1015;y1=305
        txt(x0,222,('Development  /  556 questions' if split=='dev' else 'Historical test  /  1,107 questions'),38,bold=True)
        xmax=1 if axis=='call_rate' else 5*(__import__('math').ceil(max(v[axis] for v in t.values())/5))
        ymin=.60;ymax=.94
        pos=lambda v:(x0+(x1-x0)*v[axis]/xmax,y0-(y0-y1)*(v['vanilla']['mean']-ymin)/(ymax-ymin))
        for pct in (60,65,70,75,80,85,90):
            y=y0-(y0-y1)*(pct/100-ymin)/(ymax-ymin)
            d.line((x0,y,x1,y),fill='#dce4e6',width=2);txt(x0-18,y,str(pct)+'%',27,anchor='rm')
        for i in range(6):
            x=x0+(x1-x0)*i/5
            txt(x,y0+25,f'{20*i}%' if axis=='call_rate' else f'{xmax*i/5:g}',28,anchor='ma')
        d.line((x0,y1,x0,y0,x1,y0),fill='#34494e',width=3)
        txt((x0+x1)/2,y0+85,'Tool calls / question' if axis=='call_rate' else 'Seconds / question'+(' (component replay)' if split=='dev' else ' (projected)'),30,anchor='ma')
        for arm in ('CE-budget','Margin','Entropy','CE','RL'):
            color=COLORS[arm]
            for name,v in t.items():
                if name.split(':')[0]==arm:
                    x,y=pos(v);d.ellipse((x-3,y-3,x+3,y+3),fill=color)
            pts=[pos(t[n]) for n in fronts[split][axis][arm]]
            if len(pts)>1:d.line(pts,fill=color,width=5)
        x,y=pos(t['Init']);d.polygon([(x,y-13),(x+13,y),(x,y+13),(x-13,y)],fill='#263638')
        for label,k in protocol['picks'].items():
            v=t[k];x,y=pos(v);lo,hi=v['vanilla']['ci95']
            yy=lambda p:y0-(y0-y1)*(p-ymin)/(ymax-ymin)
            d.line((x,yy(lo),x,yy(hi)),fill=COLORS['RL'],width=4)
            for e in (lo,hi):d.line((x-8,yy(e),x+8,yy(e)),fill=COLORS['RL'],width=3)
            d.ellipse((x-10,y-10,x+10,y+10),fill='white',outline=COLORS['RL'],width=4)
            lower=label.startswith('Balanced');txt(x+13,yy(lo)+10 if lower else yy(hi)-38,'B' if lower else 'H',28,COLORS['RL'],bold=True)
    for j,arm in enumerate(('RL','Entropy','Margin','CE-budget','CE')):
        x=115+j*503;d.line((x,1200,x+55,1200),fill=COLORS[arm],width=6);txt(x+68,1200,LABELS[arm],28,anchor='lm')
    txt(115,1254,'Dots: all frozen grid points. Lines: within-method nondominated points. Diamond: Init.  B: Balanced-Pareto.  H: High-Accuracy.',27)
    im.save(out/('call_rate_accuracy.png' if axis=='call_rate' else 'latency_accuracy.png'),dpi=(300,300))


def report(out):
    m=read(out/'metrics.json');cfg=read(out/'protocol.json');matches=read(out/'rate_matches.json')
    f=read(out/'pareto_points.json');oof=read(out/'oof.json')
    for axis in ('call_rate','latency_s'):figure(out,m,cfg,f,axis)
    lines=['# P3a 成本感知工具路由','',
        '用途：比较同一冻结回答器上的二动作路由，确定准确率、实际调用和预计资源用量的取舍。dev 与历史 test 的结果用于检验训练集预选的策略。','',
        '## 五折选择与冻结','',
        '训练集 2,247 题、2,246 个来源组。每个留出折独立拟合题干词及二元词组的 IDF，只用原图循环概率的 margin、entropy、votes、JS、公开题干与选项数计算邻域。每个种子在 24、64、160 个邻居中按九个非负代价下的折外平均净效用选择邻域大小。推理入口不接收来源、金标、类别、side、match 或工具观察。','',
        'Skip 使用 SFT-Cyclic，Call 在旧调用题使用增强 Init，在旧跳过题使用封存的强制调用读出（有观察时读取循环标记图，无观察时回退原图）。旧 Init 仅控制对应基线。每次调用的单位代价为 1。对于邻域内的真实收益差，Bernoulli 策略的期望净收益为 p × (平均收益差 − λ)，闭式最优决策为该差值大于零时调用。CE 对相同邻居的净收益正负做加权交叉熵，另列 CE 概率阈值扫点作为预算对齐对照。','',
        '训练 OOF 以最高准确率选 High-Accuracy，以相对 Init 准确率下降至多 1 个百分点的最低调用率选 Balanced-Pareto。额外负 λ 是调用补贴，用于展示高调用端，两个代表工作点只从非负成本中选择。','',
        '| 工作点 | λ | 训练 OOF 调用 | 训练 OOF 准确率 |','|---|---:|---:|---:|']
    for label,k in cfg['picks'].items():lines.append(f"| {label} | {k.split(':')[1]} | {sum(v['rate'] for v in oof[k])/3:.2%} | {sum(v['accuracy'] for v in oof[k])/3:.2%} |")
    lines+=['','以下各点按训练 OOF 调用率最接近预设网格选取，用于展示整段曲线。负 λ 表示以调用补贴展示高调用率区域。','',
            '| λ | 训练调用率 | dev 调用率 / 准确率 | test 调用率 / 准确率 |','|---:|---:|---:|---:|']
    for budget in (.2,.4,.6,.8,.95,1.):
        k=min((n for n in oof if n.startswith('RL:')),key=lambda n:abs(sum(v['rate'] for v in oof[n])/3-budget))
        display=[f"{m[split][k]['call_rate']:.2%} / {m[split][k]['vanilla']['mean']:.2%}" for split in ('dev','test')]
        lines.append(f"| {k[3:]} | {sum(v['rate'] for v in oof[k])/3:.2%} | "+' | '.join(display)+' |')
    lines+=['','## 评测主表','','随机行为每个种子独立按该种子的训练 OOF 调用率做 128 次伯努利重采样。下表列冻结参数的结果，完全按评测集实际调用率匹配的描述性对照另见下节。准确率与每题平均成本均覆盖全分母。','',
        '| 划分 | 方法 | 调用率 | Vanilla | Circular | Vanilla 逐种子答对 | 秒/题 | API 请求/题 | API token/题 |','|---|---|---:|---:|---:|---|---:|---:|---:|']
    for split,t in m.items():
        pairs=[(n,n) for n in ('Always-Skip','Always-Call','Init')]
        for label,k in cfg['picks'].items():
            pairs.extend([(label,k),('Random / '+label,'Random:'+label),('CE 同 λ / '+label,'CE'+k[2:])])
            pairs.extend([(a+' / '+label,cfg['train_matched'][label][a]['rate']) for a in ('Entropy','Margin','CE-budget')])
        for label,k in pairs:
            v=t[k];correct=' / '.join(f'{x:g}' for x in v['vanilla']['correct'])
            lines.append(f"| {split} | {label} | {v['call_rate']:.2%} | {v['vanilla']['mean']:.2%} | {v['circular']['mean']:.2%} | {correct} | {v['latency_s']:.2f} | {v['api_requests']:.2f} | {v['api_tokens']:.0f} |")
    lines+=['','## 同题比较与资源节省','','每个来源整体抽取，三个种子共享同一抽样，2,000 次，种子 20260920。下表为 RL 减对照的原序差值。两种冻结动作都融合真实物理循环排列，逐题原序和 Circular 分别判分。各点的两套区间、逐种子计数及错对转换保存在 metrics.json。','',
        '| 划分 | 工作点 | 对照 | 准确率差 pp [95% CI] | 错→对 / 对→错（三种子合计） |','|---|---|---|---:|---:|']
    for split,t in m.items():
        for label,k in cfg['picks'].items():
            for comparator in ('Init','CE-same-lambda','CE-budget-rate','Entropy-rate','Entropy-accuracy','Margin-rate'):
                v=t[k]['comparisons'][comparator]['vanilla'];lo,hi=v['ci95']
                lines.append(f"| {split} | {label} | {comparator} | {100*v['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {sum(v['fixed']):g} / {sum(v['harmed']):g} |")
    lines+=['','按实际调用率对齐时，可在线性混合相邻的冻结阈值后描述同预算差异。等准确率一栏为该对照在冻结阈值曲线上达到 RL 准确率所需的最低调用率，无交点记作“未达到”。这两种对齐仅用于事后比较。','',
        '| 划分 | RL 工作点 | 对照 | 同调用率精度差 pp [95% CI] | 对照等精度调用率 |','|---|---|---|---:|---:|']
    for split,table in matches.items():
        for label,arms in table.items():
            for arm,v in arms.items():
                lo,hi=v['ci95'];rate=v.get('equal_accuracy_rate')
                lines.append(f"| {split} | {label} | {arm} | {100*v['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {rate:.2%} |" if rate is not None else
                    f"| {split} | {label} | {arm} | {100*v['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {'未达到' if arm!='Random-matched' else '—'} |")
    lines+=['','## 成本口径','',
        'dev 复用 P1 每题原图时间、工具采集和标记读出时间。对旧路由未调用的题，尽量使用已保存的真实工具回执；缺失的成本分量以开发集相同选项数及部位兼容性的均值估计，无该层时回退总体均值。test 的耗时、API 请求和 token 均按该开发集分层外推；调用次数与正确数来自实际封存路由。API 请求统计归档工具步骤的尝试回执，缺少尝试列表时取最终回执；token 只计提供方披露的用量。此次重放的商业调用数为零。','']
    for split,t in m.items():
        for label,k in cfg['picks'].items():
            v=t[k];base=t['Init']
            lines.append(f"- {split} {label} 相对 Init 少 {100*v['call_rate_saved_vs_init']:.2f} 个百分点调用，节省 {v['latency_s_saved_vs_init']:.2f} 秒/题、{v['api_requests_saved_vs_init']/base['api_requests']:.2%} API 请求及 {v['api_tokens_saved_vs_init']:.0f} API token/题。")
    baseline=m['dev']['Init']
    lines+=['',f"dev 的旧 Init 每次物理 API 请求平均披露 {baseline['api_tokens']/baseline['api_requests']:,.0f} token。不同策略选择的题目不同，资源表逐题累加回执用量。"]
    for label,k in cfg['picks'].items():
        v=m['dev'][k]
        lines.append(f"- dev {label} 的 {100*v['estimated_latency_calls_per_question']:.2f}% 全分母题次需要估计至少一个调用延迟分量。")
    lines+=['','## 结果解释','',
        '高准确率点在两个划分的来源配对区间都跨过零，观察到的精度损失较小；平衡点节省更多请求，但两个划分与 Init 的差值区间均低于零。训练时 1 个百分点的容忍度没有在留出评测上得到保证。','',
        '在相同调用预算下，学习型路由在两个工作点都优于随机；与熵阈值、margin 阈值及预算匹配 CE 的差值区间则均跨零。CE 同 λ 的低调用率来自监督目标：当净收益为正的邻居不足半数时，分类器倾向跳过，即使期望净收益仍为正。预算对齐后，这个差异明显缩小。','']
    for split,table in m.items():
        rl=[v for n,v in table.items() if n.startswith('RL:')]
        counts={arm:sum(v['vanilla']['mean']>max(w['vanilla']['mean'] for w in rl if w['call_rate']<=v['call_rate']+1e-12)+1e-12
                    for n,v in table.items() if n.startswith(arm+':')) for arm in ('Entropy','Margin')}
        lines.append(f"- {split} 冻结网格中，有 {counts['Entropy']} 个熵阈值点、{counts['Margin']} 个 margin 阈值点的准确率高于同等或更低调用率的全部 RL 点。RL 对简单阈值未形成严格 Pareto 支配。")
    lines+=['','## 图表与复算','','[调用率与准确率](call_rate_accuracy.png) · [平均延迟与准确率](latency_accuracy.png) · [非支配点](pareto_points.json) · [完整指标](metrics.json) · [等预算比较](rate_matches.json) · [逐题记录](questions.jsonl.gz) · [冻结协议](protocol.json) · [独立复算](independent_recount.json)','',
        '在 spatialframe 环境设置 PYTHONPATH=src，以新目录作为 RUN，P1、P2 为对应已封存运行目录。命令顺序如下。','',
        '~~~sh','python scripts/paper_p3a_policy.py "$RUN" "$P2"','python scripts/paper_p3a_eval.py "$RUN" "$P1"',
        'python scripts/paper_p3a_score.py "$RUN" "$P1" "$OUT"','python scripts/paper_p3a_matches.py "$OUT"',
        'python scripts/paper_p3a_recount.py "$RUN" "$P1" "$OUT"','python scripts/paper_p3a_report.py "$OUT"','~~~','',
        'questions.jsonl.gz 的 bits 按 columns.json 顺序从每字节高位到低位解包。分别用 skip 或 call 的原始选项轴预测计算原序与 Circular。折外曲线见 oof.json。解压 policy_bank.json.gz 可恢复协议绑定的训练特征与收益库。','']
    (out/'README.md').write_text('\n'.join(lines))


if __name__=='__main__':report(Path(sys.argv[1]))
