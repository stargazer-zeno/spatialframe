"""Publish compact tables and independently verify P6 pair, intervention and timing counts.

Usage: RUN P5_REPORT DEST. Bind the detailed NAS measurements and export sufficient
question-level observations to reproduce all three studies without models or API.
For a segmented seed, read HTTP receipts at their physical source and charge only discarded work as overhead.
"""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import shutil
import statistics
import numpy as np
from paper_p5_final_score import bootstrap
import sys
from mirrorframe.io import sha256
from paper_p1_metrics import GOLD
from paper_p5_sources import load,rows,store
from paper_p6_live import usage
from paper_p6_resume import STATE, complete_lines


def verify_request_cost(directory, measurement, provider_cache=None):
    """Recount requests in this item's fresh directory, including retries and errors."""
    attempts=sorted(directory.glob('**/*_attempts/*.json'))
    if len(attempts)!=measurement['attempts']:
        raise ValueError('attempt count differs from original HTTP receipts')
    tokens=[0,0]
    metered=0
    for path in attempts:
        attempt=load(path)
        usage=(attempt.get('raw') or {}).get('usage')
        if usage:
            metered+=1
            tokens[0]+=usage.get('prompt_tokens',0)
            tokens[1]+=usage.get('completion_tokens',0)
            if provider_cache is not None:
                details=(usage.get('billing_usage') or {}).get('gemini_usage_metadata') or {}
                cached=details.get('cachedContentTokenCount')
                if cached is None:
                    cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens')
                if cached is not None:
                    provider_cache['attempts_reporting_cache']+=1
                    provider_cache['attempts_with_cached_tokens']+=int(cached>0)
                    provider_cache['reported_cached_input_tokens']+=cached
    if (metered,tokens[0],tokens[1])!=(measurement['usage_receipts'],measurement['prompt_tokens'],measurement['completion_tokens']):
        raise ValueError('usage differs from original HTTP receipts')
    if not measurement['call'] and attempts:
        raise ValueError('skip arm sent an API request')
    return len(attempts)


def receipt_origins(run, folder, data, binding):
    """Resolve the physical attempt for each exported row using the signed question ranges."""
    if binding.get('mode') != 'segmented':
        return [folder] * len(data), []
    source_map = folder / 'segments.json'
    if (sha256(source_map) != binding['segments']
            or sha256(run / STATE / 'amendment.json') != binding['amendment']):
        raise ValueError('segmented binding mismatch')
    parts = load(source_map)
    result = []
    for part in parts:
        raw = run / part['source']
        count = 3 * part['questions']
        if (part['first_index'] * 3 != len(result) or sha256(raw/'measurements.jsonl') != part['rows']
                or sha256(raw/'binding.json') != part['binding']):
            raise ValueError('changed physical segment or gap in assembly')
        original = complete_lines(raw/'measurements.jsonl')[:count]
        if len(original) != count or original != data[len(result):len(result) + count]:
            raise ValueError('segmented export differs from original measurements')
        result.extend([raw] * count)
    if len(result) != len(data):
        raise ValueError('segmented source map does not cover all measurements')
    return result, parts


def discarded_work(folder, accepted):
    """Subtract the accepted prefix once; keep attempts made after the last timed row."""
    data = complete_lines(folder/'measurements.jsonl')
    if data[:len(accepted)] != accepted:
        raise ValueError('accepted rows must be an exact physical prefix')
    remaining = data[len(accepted):]
    costs = usage(folder)
    for key in costs:
        costs[key] -= sum(row[key] for row in accepted)
        if key == 'api_seconds' and abs(costs[key]) < 1e-8:
            costs[key] = 0.
        if costs[key] < 0:
            raise ValueError('negative discarded cost for ' + key)
    if not remaining and not costs['attempts']:
        return None
    return dict(completed_trials=len(remaining), accepted_trials=len(accepted),
                rows_sha256=sha256(folder/'measurements.jsonl') if (folder/'measurements.jsonl').exists() else None,
                timed_seconds=math.fsum(row['wall_seconds'] for row in remaining), **costs)


def publish(run,p5,dest):
    frames=load(run/'frames.json');effects=load(run/'intervene/metrics.json');cost=load(run/'live/metrics.json')
    protocol=load(run/'protocol.json');out=dest/'questions.jsonl.gz'
    dest.mkdir(parents=True,exist_ok=True)
    gold={r['id']:ord(r['answer'])-65 for r in rows(GOLD/'val_gold.jsonl')}
    header=['# P6 参考系、因果干预与系统效率','',
        '原协议在开封前冻结。配对诊断覆盖 Gemini 单模型标注的 312 张照片，干预实验覆盖官方 556 道开发题，实测成本使用预先抽取的 100 道开发题。','',
        '## 同图参考系诊断','','下表报告三个种子的原始排列平均正确率。两题均对要求同一张照片的身体题和画面题同时正确。','',
        '| 规模 | 方法 | 身体 | 画面 | 两题均对 | 仅身体对 | 仅画面对 |','|---|---|---:|---:|---:|---:|---:|']
    verified=defaultdict(int)
    accepted_from_partial=defaultdict(list)
    accounted_startups=set()
    with gzip.open(out,'xt',encoding='utf-8') as writer:
        def append(obj):writer.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
        dataset=defaultdict(dict)
        with gzip.open(p5/'questions.jsonl.gz','rt') as stream:
            for line in stream:
                obj=json.loads(line);dataset[obj['size'],obj['pair']][obj['frame']]=obj
        for size,section in frames['results'].items():
            for metric,table in section.items():
                for arm in protocol['p6a']['arms']:
                    decomp=table[arm]
                    for i,seed in enumerate(map(str,protocol['seeds'])):
                        counts=defaultdict(int)
                        for (scale,pair),sample in dataset.items():
                            if scale!=size:continue
                            hits={}
                            for frame,row in sample.items():
                                prediction=row['seeds'][seed]['predictions'][arm]
                                hits[frame]=(prediction[0]==row['gold'] if metric=='Vanilla' else set(prediction)=={row['gold']})
                            b,s=hits['body'],hits['screen']
                            counts['body']+=b;counts['screen']+=s
                            counts[['neither','screen_only','body_only','both'][2*int(b)+int(s)]]+=1
                            append(dict(stage='frames',size=size,pair=pair,seed=seed,metric=metric,arm=arm,**hits))
                        assert all(counts[k]==v['counts'][i] for k,v in decomp.items())
                        verified['frame_decompositions']+=1
                    if metric=='Vanilla':
                        vals=' | '.join(f"{100*decomp[k]['accuracy']:.2f}%" for k in ('body','screen','both','body_only','screen_only'))
                        header.append(f'| {size} | {arm} | {vals} |')
        header+=['','下表给出加入显式几何融合（Init 相对 R-Marked）后，两题均对率的变化。以元数据来源组为单位配对重采样 2,000 次。','',
                 '| 规模 | 两题均对率差（百分点） | 95% 区间 | 新增两题均对（逐种子） | 失去两题均对（逐种子） |',
                 '|---|---:|---|---|---|']
        for size,section in frames['results'].items():
            contrast=section['Vanilla']['paired_differences']['Init minus R-Marked']
            lo,hi=contrast['ci95_pp']
            header.append(f"| {size} | {contrast['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {contrast['fixed']} | {contrast['harmed']} |")
        header+=['','### 人体二选中的参考系切换','','以下为开封后的描述性拆分，仅用比较双方均为左右二选的人体题。按身体标签与画面标签是否同侧分组，全量预注册指标仍使用前表的 312 对。','',
                 '| 规模 | 标签关系 | 题对 | R-Marked 两题全对 | Init 两题全对 |',
                 '|---|---|---:|---:|---:|']
        frame_diagnostic={}
        for size in ('4B','9B'):
            frame_diagnostic[size]={}
            for same in (True,False):
                subset=[pair for (scale,_),pair in dataset.items() if scale==size and pair['body']['family']=='human2'
                        and (pair['body']['gold']==pair['screen']['gold'])==same]
                label='同侧' if same else '异侧'
                counts={arm:[sum(all(row['seeds'][str(seed)]['predictions'][arm][0]==row['gold'] for row in pair.values())
                                 for pair in subset) for seed in protocol['seeds']] for arm in ('R-Marked','Init')}
                denom=len(subset)*len(protocol['seeds'])
                header.append(f"| {size} | {label} | {len(subset)} | {sum(counts['R-Marked'])/denom:.2%} | {sum(counts['Init'])/denom:.2%} |")
                frame_diagnostic[size][label]=dict(n=len(subset),pair_correct_by_seed=counts)
        header+=['','两参考系标签异侧的 137 道人体题中，加入显式几何后两题全对率在两个规模上均下降；同侧的 52 题均上升。这个拆分与融合规则偏向解剖左右的解释一致。单模型参考答案和非随机划分限制了因果解释。']
        header+=['','## 工具故障干预','','SFT+Overlay 在可用时读取标记图。翻转仅改变几何符号的左右；错框使用不重叠的真实检测候选或已观测区域，缺少候选时保留原题。每个种子的题数均为 556。','',
                 '| 方法 | 条件 | 实际受干预题数（逐种子） | Vanilla | 纠错（逐种子） | 致错（逐种子） | 相对清洁条件 95% CI（百分点） |','|---|---|---|---:|---|---|---|']
        changes=defaultdict(list)
        for i,seed in enumerate(map(str,protocol['seeds'])):
            bank=load(run/'intervene/blind'/(seed+'.json'))
            assert len(bank)==len({v['id'] for v in bank})==556
            for v in bank:
                for condition,exposed in v['exposed'].items():
                    if not exposed and v['predictions'][condition]!=v['predictions']['clean']:
                        raise ValueError('unexposed question changed under '+condition)
                append(dict(stage='intervene',seed=seed,gold=gold[v['id']],**v))
            for arm,table in effects['results'].items():
                for metric,conds in table.items():
                    for name,row in conds.items():
                        clean=[];perturbed=[]
                        for v in bank:
                            for arr,c in [(clean,'clean'),(perturbed,name)]:
                                pred=v['predictions'][c][arm];y=gold[v['id']]
                                arr.append(pred[0]==y if metric=='vanilla' else set(pred)=={y})
                        assert row['correct'][i]==sum(perturbed) and row['fixed'][i]==sum(b and not a for a,b in zip(clean,perturbed))
                        assert row['harmed'][i]==sum(a and not b for a,b in zip(clean,perturbed))
                        changes[arm,metric,name].append(np.asarray(perturbed,int)-np.asarray(clean,int))
                        verified['intervention_cells']+=1
                        if metric=='vanilla' and i==0:
                            lo,hi=row['ci95_pp']
                            header.append(f"| {arm} | {name} | {row['exposed']} | {row['acc']:.2%} | {row['fixed']} | {row['harmed']} | [{lo:+.2f}, {hi:+.2f}] |")
        ci=bootstrap([v['group'] for v in bank])
        relative_effects={}
        header+=['','下表比较同一扰动对两种方法的影响。差值为 AG-Agent 的准确率变化减去 SFT+Overlay 的准确率变化；负值表示 AG-Agent 在该扰动下损失更多。','',
                 '| 条件 | Vanilla 差值 [95% CI]（百分点） | Circular 差值 [95% CI]（百分点） |','|---|---:|---:|']
        for condition in ('remove','flip','wrong'):
            display=[]
            relative_effects[condition]={}
            for metric in ('vanilla','circular'):
                gap=np.subtract(changes['agent',metric,condition],changes['overlay',metric,condition])
                delta=100*float(gap.mean());lo,hi=ci(gap)
                relative_effects[condition][metric]=dict(delta_pp=delta,ci95_pp=[lo,hi])
                display.append(f'{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]')
            header.append(f"| {condition} | {display[0]} | {display[1]} |")
        header+=['','冻结的 AG-Agent 在清洁开发集上表现最好，但对错误的解剖符号尤其敏感。单独翻转左右时，原序准确率从 85.55% 降到 33.21%，三个种子各有 307 道原本答对的题变错。仅使用标记图的对照在此条件下获得相同像素，其答案保持一致。移除证据和替换为真实错框也降低了 AG-Agent 的准确率。清洁数据上的几何收益伴随着可以测量的错误传递风险。']
        header+=['','## 单卡无缓存开销','','每个策略、种子和问题都从原图重新前向，调用动作使用新生成的工具证据。统计包含真实 API 等待和条件读出，初始化单独计时。三种策略共享常驻的回答器、检测器与姿态模型，因此 Always-Skip 的显存数据包含常驻工具。','',
                 '| 策略 | 平均秒/题 | P50 | P95 | 工具调用 | API 请求 | API 输入 / 输出 token | GPU 采样峰值 GiB |','|---|---:|---:|---:|---:|---:|---:|---:|']
        byarm=defaultdict(list)
        hardware={}
        provider_cache={arm:dict(attempts_reporting_cache=0,attempts_with_cached_tokens=0,reported_cached_input_tokens=0)
                        for arm in protocol['p6c']['arms']}
        for seed in protocol['seeds']:
            seal,=(run/'live'/str(seed)).glob('*/seal.json');assert sha256(seal)==cost['bindings'][str(seed)]
            binding=load(seal.parent/'binding.json')
            trials=rows(seal.parent/'measurements.jsonl')
            origins,parts=receipt_origins(run,seal.parent,trials,binding)
            segments=[]
            for part in parts:
                begin=3*part['first_index']
                selected=trials[begin:begin+3*part['questions']]
                accounted_startups.add(run/part['source'])
                summary={k:v for k,v in part.items() if k!='http_sha256'}
                summary['selected_totals']={k:sum(r[k] for r in selected) for k in
                                            ('attempts','usage_receipts','prompt_tokens','completion_tokens','wall_seconds')}
                segments.append(summary)
            hardware[str(seed)]=dict(gpu=binding['gpu'],attempt=seal.parent.name,startup_seconds=binding['startup_seconds'],
                                     timing_mode=binding.get('mode','continuous'),
                                     segments=segments,
                                     mean_seconds={arm:statistics.mean(r['wall_seconds'] for r in trials if r['arm']==arm)
                                                   for arm in protocol['p6c']['arms']})
            for r,origin in zip(trials,origins,strict=True):
                if parts:
                    accepted_from_partial[origin].append(r)
                verified['api_attempts_recounted']+=verify_request_cost(origin/r['arm']/r['id'],r,provider_cache[r['arm']])
                append(dict(stage='live',seed=seed,gold=gold[r['id']],**r));byarm[r['arm']].append(r)
        for arm,v in cost['arms'].items():
            obs=byarm[arm];times=[r['wall_seconds'] for r in obs];counts=v['totals']
            assert len(times)==300 and math.isclose(statistics.mean(times),v['mean_seconds']) and math.isclose(statistics.median(times),v['p50_seconds'])
            tail=statistics.quantiles(times,n=100,method='inclusive')[94]
            if not math.isclose(tail,v['p95_seconds']) or not math.isclose(math.fsum(times),v['total_wall_seconds']):
                raise ValueError(f'{arm} tail latency or total time differs from timed trials')
            if (max(r['device_peak_sampled'] for r in obs)!=v['device_peak_bytes']
                    or max(r['cuda_peak_allocated'] for r in obs)!=v['torch_peak_allocated_bytes']):
                raise ValueError(f'{arm} peak memory differs from timed trials')
            for k,t in counts.items():assert math.isclose(sum(r[k] for r in obs),t)
            verified['systems_arms_recounted']+=1
            verified['physical_measurements']+=len(times)
            header.append(f"| {arm} | {v['mean_seconds']:.2f} | {v['p50_seconds']:.2f} | {v['p95_seconds']:.2f} | {counts['call']} | {counts['attempts']} | {counts['prompt_tokens']} / {counts['completion_tokens']} | {v['device_peak_bytes']/2**30:.2f} |")
    header+=['','每一行覆盖相同的 300 次实测（100 题 × 3 种子）。下表的组件耗时为逐题均值，检测器运行于 GPU，RTMW 姿态估计运行于 CPU。','',
        '| 策略 | 题内端到端总秒数 | 检测秒/题 | 姿态秒/题 | API 秒/题 | 本地视觉 / 文本 token 每题 | 原序答对数（逐种子） |',
        '|---|---:|---:|---:|---:|---:|---|']
    for arm,v in cost['arms'].items():
        n=v['measured_runs'];tot=v['totals']
        header.append(f"| {arm} | {v['total_wall_seconds']:.2f} | {tot['detector_s']/n:.3f} | {tot['pose_s']/n:.3f} | {tot['api_seconds']/n:.2f} | {tot['visual_tokens']/n:.1f} / {tot['text_tokens']/n:.1f} | {v['correct_by_seed']} |")
    for baseline,delta in cost['balanced_minus'].items():
        lo,hi=delta['ci95_seconds']
        header.append(f"- Balanced-Pareto 相对 {baseline} 的平均耗时差为 {delta['delta_mean_seconds']:+.2f} 秒/题，来源配对 95% CI [{lo:+.2f}, {hi:+.2f}]。")
    header+=['','每个种子的三个策略在同一张 RTX 3090 上交替运行。下表给出物理卡 UUID、计时前的初始化开销及各策略平均秒数。不同种子的绝对耗时也受运行时段、API 服务和设备差异影响。','',
             '| 种子 | GPU UUID | 初始化秒数 | Always-Skip 秒/题 | Always-Call 秒/题 | Balanced-Pareto 秒/题 |',
             '|---|---|---:|---:|---:|---:|']
    for seed,device in hardware.items():
        means=device['mean_seconds']
        header.append(f"| {seed} | {device['gpu']} | {device['startup_seconds']:.2f} | {means['Always-Skip']:.2f} | {means['Always-Call']:.2f} | {means['Balanced-Pareto']:.2f} |")
        if device['timing_mode']=='segmented':
            amendment=run/STATE/'amendment.json'
            shutil.copyfile(amendment,dest/'protocol_amendment.json')
            shutil.copyfile(run/'live'/seed/STATE/'segments.json',dest/'segments.json')
    if accepted_from_partial:
        header[4:4]=['P6c 前两种子为连续实测。第三种子在多次中断后获准按整题续跑，沿用前 78 题并从第 79 题补测。该修订登记于补测前。[协议修订](protocol_amendment.json) · [分段来源](segments.json) · [续跑过程](resume_execution.json) · [请求独立复算](systems_cost_recount.json)','']
        header+=['','### 末种子分段计时','','表中均值和分位数来自实际完成的逐题测量。第三种子的初始化栏为各段初始化秒数之和。各段之间的停机时间不计入逐题延迟。样本取自成功完成三种策略的整题，未完成题的等待可能使正式延迟低估实际重试成本。','',
                 '| 种子 | 物理来源 | 纳入题号（从 1 开始） | 初始化秒 | 题内实测秒 | HTTP 请求 | 输入 / 输出 token |','|---|---|---:|---:|---:|---:|---:|']
        for seed,device in hardware.items():
            for part in device['segments']:
                first=part['first_index']
                span=f"{first+1}–{first+part['questions']}" if part['questions'] else '无'
                v=part['selected_totals']
                header.append(f"| {seed} | {part['source']} | {span} | {part['startup_seconds']:.2f} | {v['wall_seconds']:.2f} | {v['attempts']} | {v['prompt_tokens']} / {v['completion_tokens']} |")
    header+=['','无缓存口径指客户端逐题重算并发送新请求。供应商可在服务端复用部分输入，实测墙钟耗时包含这一行为。各策略回执里显式报告的缓存输入如下。','',
             '| 策略 | 含缓存字段的尝试 | 报告非零缓存的尝试 | 缓存输入 token |','|---|---:|---:|---:|']
    for arm,values in provider_cache.items():
        header.append(f"| {arm} | {values['attempts_reporting_cache']} | {values['attempts_with_cached_tokens']} | {values['reported_cached_input_tokens']} |")
    header+=['','GPU 显存以 50 毫秒间隔采样，另存 PyTorch 分配器峰值。API 开销按回执 token 计量，缺少可独立核对的美元账单。各策略耗时总量、检测与姿态估计耗时、模型视觉与文本 token、Circular 结果和来源配对区间见 [完整统计](metrics.json)。']
    excluded={}
    physical=[p.parent for p in (run/'live').glob('*/*/measurements.jsonl')]
    physical.extend((run/STATE/'attempts').glob('*/raw'))
    for folder in sorted(physical):
        if (folder/'seal.json').exists():
            continue
        extra=discarded_work(folder,accepted_from_partial.get(folder,[]))
        if extra is not None:
            root=run/'live' if folder.is_relative_to(run/'live') else run
            extra['additional_startup_seconds']=0. if folder in accounted_startups else load(folder/'binding.json')['startup_seconds']
            excluded[str(folder.relative_to(root))]=extra
    if excluded:
        header+=['','### 中断运行的额外开销','','下表统计正式测量以外的已计时条数与全部落盘请求，含中断题已发起的请求。已纳入正式结果的整题及其回执只计一次。缺少响应的请求费用未知。','',
                 '| 种子 / 尝试 | 额外计时条数 | 额外计时秒数 | 额外初始化秒 | API 请求 | 带用量回执 | 输入 / 输出 token |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for name,val in excluded.items():
            header.append(f"| {name} | {val['completed_trials']} | {val['timed_seconds']:.2f} | {val['additional_startup_seconds']:.2f} | {val['attempts']} | {val['usage_receipts']} | {val['prompt_tokens']} / {val['completion_tokens']} |")
    shutil.copyfile(run/'protocol.json',dest/'protocol.json')
    store(dest/'metrics.json',dict(frames=frames,posthoc_human_frame_diagnostic=frame_diagnostic,interventions=effects,agent_minus_overlay_change=relative_effects,systems=cost,provider_cache=provider_cache,
                                  excluded_system_attempts=excluded,systems_by_seed=hardware))
    store(dest/'independent_recount.json',dict(**verified,questions=sha256(out)))
    store(dest/'audit.json',dict(source_run=str(run),source_freeze=sha256(run/'source_freeze.json'),
          frame_sha=sha256(run/'frames.json'),intervention_sha=sha256(run/'intervene/metrics.json'),
          systems_sha=sha256(run/'live/metrics.json'),source_p5=frames['p5_questions']))
    (dest/'README.md').write_text('\n'.join(header)+'\n')


if __name__=='__main__':publish(*(Path(arg).resolve() for arg in sys.argv[1:]))
