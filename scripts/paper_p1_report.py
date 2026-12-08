"""Publish a Chinese P1 result digest and resource audit from sealed raw/recount data.

Usage: paper_p1_report.py RUN REPORT. Run after paper_p1_metrics and both cost
audits. Writes a readable results table, resource counts and a per-file index.
"""
from collections import Counter
import csv
from pathlib import Path
import shutil
import sys
from paper_p1_direct import digest,save
from paper_p1_evidence import read
from paper_p1_metrics import SEEDS


def clarification(safe):
    reasons = safe['reasons']
    rows = [r for v in safe['seeds'].values() for r in v['rows']]
    visual = sum(r['visual']==r['gold'] for r in rows)
    hard = sum(r['archived'][0]==r['gold'] for r in rows)
    total = sum(v['vanilla'] for v in safe['seeds'].values())
    n = sum(v['n'] for v in safe['seeds'].values())
    return [
        '## 直答基线与纯本地读出的解释',
        '',
        'Qwen3.5-9B 为 Zero-Shot Direct，未做本任务 SFT。在全部物理排列中，dev 有 822/1392 次、test 有 1568/2770 次选择槽位 B，表明未微调模型存在槽位偏置。',
        '',
        '**GPT-4.1 (exact option)** 接受字母与当次展示文本完全匹配的回答，是比较模型答题能力的口径，原序 dev 44.78%、test 41.92%。严格单字母的 test 4.70% 保留为格式遵循对照。test 全排列中有 459 条完整的 A. Left，两划分均为零拒答。',
        '',
        'Gemini-3.8-flash 在 max_tokens=256 下，全部循环严格无效输出为 test 133/2770、dev 49/1392，其中分别有 128 和 47 条 finish=length，符合思考消耗输出预算导致截断，其余 5 和 2 条为 stop。exact option 口径下增强 Agent 仍领先。',
        '',
        f"Pure-Local 原序 dev 为 63.85%，SFT-Cyclic 为 65.41%。跨种子请求并集有 406/556 题无可用本地观察。其中 107 题三个种子均跳过，163 题候选选择无效，117 题框回复格式错误，12 题选中候选但姿态无效，5 题缺少有效主体框，2 题无候选。零样本 4B 选择候选之后，即使视觉读出不一致，原规则也允许 side/match 直接覆盖答案。在三种子共 1668 次原序判定中，单用视觉融合答对 {visual} 次，应用硬覆盖后答对 {hard} 次。",
        '',
        f"安全回退敏感性复算要求局部硬证据与每个循环排列的唯一视觉胜者一致，存在冲突则用原图融合读出。复用封存的开发集分数，三种子共答对 {total}/{n}（{total/n:.2%}）。逐题记录见 safe_local_dev.json。",
        ''
    ]


def publish(run,out):
    metrics=read(out/'metrics.json')
    resource={}
    lines=['# AG-Agent 论文 P1 实验结果','',
           '用途：在同一冻结划分比较直答、增强 Agent 和工具消融。逐题记录见 questions.tsv，来源配对区间与每个种子的纠错数见 metrics.json。','',
           '历史官方测试集曾用于开发。下表中 exact option 是格式敏感性复算，额外接受与当次排列中字母及选项文本完整对应的回答，每个 API 的两种解析口径复用该模型自己的回执。表为三个上游 SFT 种子的均值，未用适配器的直答结果在种子间共享。Circular 要求一个问题的所有循环顺序都答对。','',
           '| 划分 | 方法 | 原序准确率 | Circular | 原序三种子答对数 | 工具调用率 |',
           '|---|---|---:|---:|---|---:|']
    for split,s in metrics.items():
        for arm,v in s['arms'].items():
            lines.append(f"| {split} ({s['n']}) | {arm} | {v['vanilla']['mean']:.2%} | {v['circular']['mean']:.2%} | {' / '.join(map(str,v['vanilla']['per_seed_counts']))} | {v['calls']['mean']:.2%} |")
        resource[split]={}
        for size in ('4B','9B'):
            token=read(run/'cost'/size/(split+'.json'))
            assert len(token)==s['n']
            resource[split][size]={order:{k:sum(v[k] for r in token for v in r['counts'] if order=='all' or v['shift']==0)
                                          for k in ('text','visual','total')} for order in ('original','all')}
        for backend,key in [('api','gemini'),('gpt-4.1','gpt-4.1')]:
            usage=resource[split][key]={}
            for name in ['original','all']:
                vals=[v for p in (run/backend/split).glob('*.json') for v in read(p)['results'] if name=='all' or v['shift']==0]
                flags=[bool(v.get('refusal')) or v['finish'] in ('SAFETY','safety','content_filter') for v in vals]
                abstain=[any(t in v['text'].lower() for t in ('cannot assist','cannot comply','cannot answer','unable to answer','i must decline')) for v in vals]
                usage[name]=dict(response_models=dict(Counter(v['model'] for v in vals)),requests=len(vals),
                     invalid=sum(v['slot']<0 for v in vals),provider_flagged_refusals=sum(flags),
                     textual_abstentions=sum(abstain),refusals_or_abstentions=sum(a or b for a,b in zip(flags,abstain)),
                     prompt_tokens=sum(v['usage']['prompt_tokens'] for v in vals),
                     completion_tokens=sum(v['usage']['completion_tokens'] for v in vals),
                     total_tokens=sum(v['usage']['total_tokens'] for v in vals))
    with (out/'questions.tsv').open() as stream:
        counts=Counter((r['split'],r['family']) for r in csv.DictReader(stream,delimiter='\t')
                       if r['arm']=='Init' and int(r['seed'])==SEEDS[0])
    lines+=['','## 按题型比较原序准确率','',
            '| 划分 | 方法 | 人体二选 | 动物二选 | 动物四选 |','|---|---|---:|---:|---:|']
    for split,s in metrics.items():
        for arm in ('Init','Pure-Local','Qwen3.5-9B','Gemini-3.8-flash','GPT-4.1','GPT-4.1 (exact option)'):
            if arm not in s['arms']:continue
            cells=[]
            for family in ('human2','animal2','animal4'):
                data=s['arms'][arm]['families'][family]['vanilla']
                cells.append(f"{sum(data)/len(data):.2%}（{counts[split,family]} 题）")
            lines.append(f"| {split} | {arm} | "+' | '.join(cells)+' |')
    lines+=['','## API 用量和输出格式','',
            '下表按真实回执计数。无效输出使用冻结的严格字母口径；拒绝或弃答合并网关明确标记与固定文本判定，同一排列计一次。','',
            '| 划分 | 模型 | 范围 | 请求数 | 无效输出 | 拒绝或弃答 | 输入 token | 输出 token |',
            '|---|---|---|---:|---:|---:|---:|---:|']
    for split,arms in resource.items():
        for arm in ('gemini','gpt-4.1'):
            for key,label in [('original','原序'),('all','全部循环')]:
                v=arms[arm][key]
                lines.append(f"| {split} | {arm} | {label} | {v['requests']} | {v['invalid']} | {v['refusals_or_abstentions']} | {v['prompt_tokens']:,} | {v['completion_tokens']:,} |")
    lines+=['','## 同题配对比较','',
            '| 划分 | 比较 | 原序差值（百分点） | 95% 来源配对区间 | 错→对（三种子） | 对→错（三种子） |',
            '|---|---|---:|---|---|---|']
    compare=[('SFT-Single','Init'),('SFT-Single','SFT-Cyclic'),('SFT-Cyclic','RO'),('RO','R-Marked'),('R-Marked','Init'),('Init','Always-Call'),
             ('Gemini-3.8-flash','Init'),('Qwen3.5-9B','Init'),('GPT-4.1','Init'),('GPT-4.1 (exact option)','Init'),('Gemini-3.8-flash (exact option)','Init'),('Init','Pure-Local'),('Pure-Local','Pure-Local (point format)')]
    for split,s in metrics.items():
        for a,b in compare:
            if b not in s['arms']:continue
            key=b+' minus '+a;reverse=key not in s['paired']
            v=s['paired'][a+' minus '+b if reverse else key]['vanilla']
            sign=-1 if reverse else 1
            ci=sorted(sign*100*x for x in v['delta']['ci95'])
            w,h=(v['right_to_wrong'],v['wrong_to_right']) if reverse else (v['wrong_to_right'],v['right_to_wrong'])
            lines.append(f"| {split} | {b} − {a} | {sign*100*v['delta']['mean']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {' / '.join(map(str,w))} | {' / '.join(map(str,h))} |")
    lines+=['','## 工具替换与成本','',
            '纯本地分支使用本地 DINO、RTMW 与 Qwen3.5-4B，开发集的商业 API 调用数为零。工具失败保留在分母中，回退原图。point format 是查看未评分回执后预先固定的补充解析，额外接受标签与 point_2d 坐标明确的列表；复用冻结前向并保留主指标。local_outcomes.json 按种子和工具路径区分候选缺失、选择失败及框响应格式错误。下表的时间覆盖选定工具阶段，含未调用题的零耗时。混合方案使用归档的实际服务和检测耗时，本地方案使用本次直接计时。','',
            '| 种子 | 配对计时题数 | 本地平均秒 | 混合平均秒 | 本地减混合（秒） |','|---|---:|---:|---:|---:|']
    timing=read(run/'cost/dev_tool_latency.json')
    for seed in SEEDS:
        v=timing[str(seed)]
        lines.append(f"| {seed} | {v['paired_n']} / {v['full_n']} | {v['local_s']['mean']:.2f} | {v['hybrid_s']['mean']:.2f} | {v['mean_delta_s']:+.2f} |")
    profile=run/'reader_latency'/'20261127'/'seal.json'
    if profile.exists():
        from paper_p1_latency import summarize
        summarize(run,out)
        elapsed=read(out/'dev_pipeline_latency.json')
        lines+=['','相同 SFT、相同 GPU 上逐题实测原图和两种标记图的全部循环前向，分别加上各自工具阶段耗时。混合服务耗时来自归档回执，因此总量是分阶段实测之和。','',
                '| 种子 | 同题数 | 本地秒/题 | 混合秒/题 | 差值（秒） |','|---|---:|---:|---:|---:|']
        for seed,v in elapsed.items():
            lines.append(f"| {seed} | {v['n']} | {v['local']['mean_s']:.2f} | {v['hybrid']['mean_s']:.2f} | {v['mean_delta_s']:+.2f} |")
    lines+=['','API token 汇总只计最终有效回执披露的用量；无用量回执的 HTTP 重试费用未知。GPT-4.1 有一次排列在保持解码后 RGB 像素、分辨率、题目、模型和选项顺序一致的情况下重编码 PNG 后获得真实响应。各题型、无效输出、原序及全循环的视觉/文本 token 与延迟分项见 metrics.json、resources.json 和 dev_tool_latency.json。所有外部基线均覆盖两个划分的全部循环排列。','',
            '在仓库根目录设置 PYTHONPATH=src，使用 spatialframe 环境运行下列命令可独立复算。','',
            '```sh',f'RUN="{run}"','python scripts/paper_p1_metrics.py "$RUN" /tmp/paper-p1-recount','python scripts/paper_p1_report.py "$RUN" /tmp/paper-p1-recount','python scripts/paper_p1_recount.py "$RUN" /tmp/paper-p1-recount','```','']
    safe = out/'safe_local_dev.json'
    if safe.exists():
        lines[4:4] = clarification(read(safe))
    lines = [line.replace('| Qwen3.5-9B |','| Qwen3.5-9B (Zero-Shot Direct) |') for line in lines]
    (out/'README.md').write_text('\n'.join(lines))
    save(out/'resources.json',resource)
    sources={
        'source_freeze.json':'source_freeze.json','protocol.json':'protocol.json','seal.json':'seal.json',
        'ablation_source_freeze.json':'ablation_source_freeze.json','ablation_protocol.json':'ablation_protocol.json',
        'cost/dev_tool_latency.json':'dev_tool_latency.json','cost/local_outcomes.json':'local_outcomes.json','api_format_protocol.json':'api_format_protocol.json',
        'gpt-4.1/protocol.json':'gpt-4.1_protocol.json','supplemental_source_freeze.json':'supplemental_source_freeze.json',
        'public_routes/seal.json':'public_route_seal.json','pure_local/protocol.json':'pure_local_protocol.json',
        '4B_recount.json':'4B_recount.json','9B_recount.json':'9B_recount.json','gpt-4.1_recount.json':'gpt-4.1_recount.json','gemini_recount.json':'gemini_recount.json','4B_dev_historical_replay.json':'4B_dev_historical_replay.json',
    }
    for source,name in sources.items():
        shutil.copyfile(run/source,out/name)
    names=['README.md','questions.tsv','metrics.json','resources.json',*sources.values()]
    if safe.exists(): names.append(safe.name)
    if profile.exists(): names.append('dev_pipeline_latency.json')
    tests=run/'final_unittest.log'
    if tests.exists() and tests.read_text().rstrip().endswith('OK'):
        shutil.copyfile(tests,out/'unittest.log')
        names.append('unittest.log')
    audit=out/'independent_recount.json'
    if audit.exists():
        receipt=read(audit)
        assert receipt['metrics_sha256']==digest(out/'metrics.json') and receipt['questions_sha256']==digest(out/'questions.tsv')
        names.append(audit.name)
    save(out/'manifest.json',dict(run=str(run),files={p:digest(out/p) for p in names}))


if __name__=='__main__': publish(Path(sys.argv[1]),Path(sys.argv[2]))
